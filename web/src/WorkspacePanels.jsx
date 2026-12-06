import React, {
  createContext,
  useContext,
  useEffect,
  useId,
  useRef,
  useState,
} from "react";
import { createPortal } from "react-dom";
import {
  Activity,
  ArrowRight,
  ArrowUpRight,
  Check,
  CheckCheck,
  ChevronRight,
  Copy,
  Download,
  Inbox,
  Layers,
  LoaderCircle,
  RefreshCw,
  Search,
  ShieldCheck,
  Upload,
  X,
} from "lucide-react";
import "./workspace.css";
import { teamIcon } from "./teamArt.js";
import { api, validateComplaintResponse } from "./api.js";
import {
  clampPageOffset,
  isBatchStatus,
  isComplaintRecord,
  isQueuePage,
  readCsvHeader,
  scopeDescription,
  startBatchPolling,
} from "./workspaceUtils.js";
const SHORT = [
  "Credit reporting",
  "Debt collection",
  "Credit cards",
  "Bank accounts",
  "Money transfers",
  "Mortgages",
  "Student loans",
  "Vehicle finance",
  "Personal loans",
  "Prepaid cards",
  "Debt management",
];
function ResultCard({
  result,
  notify,
  onReview,
  onUpdate,
  defaultExpanded = false,
}) {
  const r = result.record,
    p = result.prediction || {},
    issues = p.issue_top_k || [],
    [expanded, setExpanded] = useState(defaultExpanded),
    [retrying, setRetrying] = useState(false),
    [retryError, setRetryError] = useState("");
  async function retryIssue() {
    if (retrying) return;
    setRetrying(true);
    setRetryError("");
    try {
      const data = await api(
        `/complaints/${r.tracking_id}/retry-issue`,
        { expected_version: r.version || 0 },
        { validate: validateComplaintResponse },
      );
      onUpdate(data);
      notify(
        data.record.issue_status === "unavailable"
          ? "Issue service is still unavailable. Your complaint is saved; retry later."
          : "Issue classification updated on the same receipt.",
      );
    } catch (e) {
      setRetryError(e.message);
      if (e.status === 409) {
        try {
          const record = await api(`/complaints/${r.tracking_id}`, undefined, {
            validate: isComplaintRecord,
          });
          onUpdate({
            record,
            prediction:
              record.prediction_metadata?.latest_prediction ||
              record.prediction_metadata?.original_prediction ||
              {},
          });
        } catch (reloadError) {
          setRetryError(reloadError.message);
        }
      }
    } finally {
      setRetrying(false);
    }
  }
  async function copy() {
    try {
      await navigator.clipboard.writeText(r.tracking_id);
      notify("Tracking receipt copied.");
    } catch {
      notify("Copy unavailable\u2014select the receipt text instead.");
    }
  }
  return (
    <section className="result-card">
      <div className="result-status">
        <CheckCheck size={18} />
        <span>CLASSIFICATION COMPLETE</span>
        <span className="status-pill">
          {r.status === "Routed" ? "Automatically classified" : r.status}
        </span>
      </div>
      <div className="result-grid">
        <div>
          <span className="eyebrow">SUGGESTED DESTINATION</span>
          <h2>{r.team_name}</h2>
          <p>
            {r.issue_label?.split(" :: ").pop() ||
              "Issue needs specialist review"}
          </p>
        </div>
        <div className="confidence">
          <strong>
            {Math.round(r.confidence * 100)}
            <small>%</small>
          </strong>
          <span>
            {r.status === "Assigned"
              ? "Original model confidence"
              : "Team confidence"}
          </span>
        </div>
      </div>
      <div className="result-actions">
        <div>
          <small>YOUR PRIVATE RECEIPT</small>
          <code>{r.tracking_id}</code>
        </div>
        <button
          className="icon-button"
          onClick={copy}
          aria-label="Copy tracking receipt"
        >
          <Copy size={17} />
        </button>
        <button className="secondary" onClick={() => setExpanded(!expanded)}>
          {expanded ? "Hide details" : "Explore the decision"}
          <ChevronRight size={15} className={expanded ? "rotate" : ""} />
        </button>
        <button className="secondary" onClick={onReview}>
          Review queue <ArrowUpRight size={15} />
        </button>
        {onUpdate &&
          r.issue_status === "unavailable" &&
          r.status !== "Assigned" && (
            <button
              className="secondary"
              disabled={retrying}
              onClick={retryIssue}
            >
              <RefreshCw size={15} className={retrying ? "spin" : ""} />
              {retrying ? "Retrying issue…" : "Retry issue classification"}
            </button>
          )}
      </div>
      {retryError && (
        <p className="inline-error" role="alert">
          {retryError}
        </p>
      )}
      {expanded && (
        <div className="decision-details">
          <div>
            <h3>
              {r.status === "Assigned"
                ? "Original model alternatives"
                : "Team alternatives"}
            </h3>
            {(p.top_k || []).map((t) => (
              <div className="prob-row" key={t.team_id}>
                <span className="prob-team">
                  <img src={teamIcon(t.team_id)} alt="" decoding="async" />
                  {t.team_name}
                </span>
                <div>
                  <i style={{ width: `${t.confidence * 100}%` }} />
                </div>
                <b>{Math.round(t.confidence * 100)}%</b>
              </div>
            ))}
          </div>
          <div>
            <h3>Issue context</h3>
            <p>
              {p.issue_result?.reason ||
                "The local statistical model uses patterns in complaint language to suggest an issue. This is not a verified factual finding."}
            </p>
            {p.issue_result?.evidence?.map((q) => (
              <blockquote key={q}>{q}</blockquote>
            ))}
            {issues.map((i) => (
              <span className="issue-chip" key={i.issue_id}>
                {i.issue_label?.split(" :: ").pop()}
              </span>
            ))}
          </div>
        </div>
      )}
    </section>
  );
}
function PageHeading({ kicker, title, description, children }) {
  return (
    <div className="page-heading compact">
      <div>
        <div className="eyebrow">
          <span />
          {kicker}
        </div>
        <h1>{title}</h1>
        <p>{description}</p>
      </div>
      {children}
    </div>
  );
}
function Teams({ teams, catalog, onTeam }) {
  const [query, setQuery] = useState("");
  return (
    <>
      <PageHeading
        kicker="THE DIRECTORY"
        title={
          <>
            Eleven teams. <em>One system.</em>
          </>
        }
        description="Explore the products and the issues each team handles."
      />
      <div className="directory-meta">
        <SearchField
          value={query}
          onChange={setQuery}
          placeholder="Find a product team…"
        />
        <span>
          {teams.length} TEAMS / {catalog.issues.length} ISSUES
        </span>
      </div>
      <div className="team-directory">
        {teams
          .filter((t) =>
            (t.name + " " + SHORT[Number(t.id.slice(1)) - 1])
              .toLowerCase()
              .includes(query.toLowerCase()),
          )
          .map((t, i) => (
            <button
              className="team-tile"
              key={t.id}
              onClick={() => onTeam(t)}
              style={{ "--tile-order": i }}
            >
              <span className="team-orbit" aria-hidden="true">
                <img
                  src={teamIcon(t.id)}
                  alt=""
                  loading="lazy"
                  decoding="async"
                />
              </span>
              <div>
                <span className="team-tile-id">{t.id}</span>
                <ArrowUpRight size={20} />
              </div>
              <h2>{SHORT[Number(t.id.slice(1)) - 1] || t.name}</h2>
              <p>{t.name}</p>
              <footer>
                {catalog.issues.filter((x) => x.team_id === t.id).length} issue
                categories <ChevronRight size={15} />
              </footer>
            </button>
          ))}
      </div>
    </>
  );
}
function SearchField({ value, onChange, placeholder }) {
  return (
    <div className="search-field">
      <Search size={17} />
      <input
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder={placeholder}
        aria-label={placeholder}
      />
      {value && (
        <button
          className="icon-button"
          onClick={() => onChange("")}
          aria-label="Clear search"
        >
          <X size={15} />
        </button>
      )}
    </div>
  );
}
function Queue({ catalog, notify, version, onChange, initialReceipt = "" }) {
  const [data, setData] = useState(null),
    [error, setError] = useState(""),
    [reviewError, setReviewError] = useState(""),
    [conflict, setConflict] = useState(false),
    [query, setQuery] = useState(initialReceipt),
    [debouncedQuery, setDebouncedQuery] = useState(initialReceipt),
    [filter, setFilter] = useState("Under review"),
    [selected, setSelected] = useState(null),
    [team, setTeam] = useState(""),
    [issue, setIssue] = useState(""),
    [note, setNote] = useState(""),
    [saving, setSaving] = useState(false),
    [loading, setLoading] = useState(true),
    [reload, setReload] = useState(0),
    [offset, setOffset] = useState(0);
  useEffect(() => {
    const timer = setTimeout(() => setDebouncedQuery(query), 250);
    return () => clearTimeout(timer);
  }, [query]);
  useEffect(() => {
    let live = true;
    const controller = new AbortController();
    setLoading(true);
    setData(null);
    setError("");
    api(
      `/complaints?status=${encodeURIComponent(filter)}&q=${encodeURIComponent(debouncedQuery)}&offset=${offset}&limit=30`,
      undefined,
      { signal: controller.signal, validate: isQueuePage },
    )
      .then((d) => {
        if (!live) return;
        const nextOffset = clampPageOffset(offset, d.total);
        if (nextOffset !== offset) {
          setData(null);
          setOffset(nextOffset);
        } else setData(d);
      })
      .catch((e) => live && e.code !== "aborted" && setError(e.message))
      .finally(() => live && setLoading(false));
    return () => {
      live = false;
      controller.abort();
    };
  }, [version, filter, debouncedQuery, offset, reload]);
  function select(r) {
    setSelected(r);
    setTeam(r.team_id);
    setIssue(r.issue_id || "");
    setNote("");
    setReviewError("");
    setConflict(false);
  }
  async function reloadDecision() {
    try {
      const latest = await api(
        `/complaints/${selected.tracking_id}`,
        undefined,
        { validate: isComplaintRecord },
      );
      setSelected(latest);
      setConflict(false);
      setReload((value) => value + 1);
      setReviewError(
        `Latest saved decision: ${latest.team_name} — ${latest.issue_label?.split(" :: ").pop() || "issue awaiting review"}. Your proposed team, issue and note are preserved. Check them before saving again.`,
      );
    } catch (e) {
      setConflict(true);
      setReviewError(`The latest decision could not be loaded. ${e.message}`);
    }
  }
  async function save(e) {
    e.preventDefault();
    if (saving || conflict) return;
    setSaving(true);
    setReviewError("");
    try {
      await api(`/complaints/${selected.tracking_id}/review`, {
        team_id: team,
        issue_id: issue,
        note,
        expected_version: selected.version || 0,
      });
      setSelected(null);
      notify("Review saved with decision history.");
      onChange();
    } catch (e) {
      if (e.status === 409) {
        setConflict(true);
        await reloadDecision();
      } else setReviewError(e.message);
    } finally {
      setSaving(false);
    }
  }
  async function retryIssue() {
    if (saving || conflict) return;
    setSaving(true);
    setReviewError("");
    try {
      const data = await api(
        `/complaints/${selected.tracking_id}/retry-issue`,
        { expected_version: selected.version || 0 },
        { validate: validateComplaintResponse },
      );
      setSelected(data.record);
      setTeam(data.record.team_id);
      setIssue(data.record.issue_id || "");
      onChange();
      if (data.record.issue_status === "unavailable") {
        setReviewError(
          "Issue service is still unavailable. You can retry later or complete the review manually.",
        );
      } else notify("Issue suggestion updated. Review it before saving.");
    } catch (e) {
      setReviewError(e.message);
      if (e.status === 409) {
        setConflict(true);
        await reloadDecision();
      }
    } finally {
      setSaving(false);
    }
  }
  return (
    <>
      <PageHeading
        kicker="HUMAN JUDGMENT"
        title={
          <>
            A second look <em>matters.</em>
          </>
        }
        description="Read the story. Confirm the issue. Give the case a clear direction."
      >
        <span className="count-badge">{data?.total ?? "\u2014"} cases</span>
      </PageHeading>
      <div className="filter-bar">
        <SearchField
          value={query}
          onChange={(v) => {
            setQuery(v);
            setOffset(0);
          }}
          placeholder="Search case text or receipt…"
        />
        <div className="segmented">
          {["Under review", "Assigned", ""].map((f) => (
            <button
              key={f}
              className={filter === f ? "chosen" : ""}
              onClick={() => {
                setFilter(f);
                setOffset(0);
              }}
            >
              {f || "All cases"}
            </button>
          ))}
        </div>
      </div>
      {error && (
        <div className="inline-error" role="alert">
          {error}
          <button
            className="secondary"
            onClick={() => setReload((value) => value + 1)}
          >
            <RefreshCw size={14} /> Reload cases
          </button>
        </div>
      )}
      {data?.scope && (
        <p className="muted small">
          Showing matches from {scopeDescription(data.scope)}.
        </p>
      )}
      <div
        className="case-list panel"
        aria-busy={loading || query !== debouncedQuery}
      >
        <div className="table-head">
          <span>CASE / NARRATIVE</span>
          <span>TEAM</span>
          <span>CONFIDENCE</span>
          <span>STATUS</span>
        </div>
        {loading || query !== debouncedQuery ? (
          <Loading />
        ) : !data ? null : data.items.length ? (
          data.items.map((r, rowIndex) => (
            <button
              className="case-row"
              data-case-receipt={r.tracking_id}
              key={r.tracking_id}
              onClick={() => select(r)}
            >
              <div className="case-preview">
                <span className="case-number" aria-hidden="true">
                  {String(offset + rowIndex + 1).padStart(2, "0")}
                </span>
                <div>
                  <small>{r.tracking_id}</small>
                  <p>{r.complaint_text}</p>
                </div>
              </div>
              <span className="case-team">
                <img
                  src={teamIcon(r.team_id)}
                  alt=""
                  loading="lazy"
                  decoding="async"
                />
                {r.team_name}
              </span>
              <span className="case-confidence">
                {r.status === "Assigned"
                  ? "Reviewed"
                  : `${Math.round(r.confidence * 100)}%`}
                {r.status !== "Assigned" && (
                  <i aria-hidden="true">
                    <b
                      style={{
                        width: `${Math.max(0, Math.min(100, r.confidence * 100))}%`,
                      }}
                    />
                  </i>
                )}
              </span>
              <span
                className={
                  "status-pill " + (r.status === "Assigned" ? "complete" : "")
                }
              >
                {r.status === "Routed" ? "Classified" : r.status}
                <ChevronRight size={13} />
              </span>
            </button>
          ))
        ) : (
          <Empty
            icon={Inbox}
            title="A clear desk."
            text="There are no cases matching this view. New complaints that need a second look will appear here."
          />
        )}
      </div>
      {data && (data.total > 30 || offset > 0) && (
        <div className="pager">
          <button
            className="secondary"
            disabled={!offset}
            onClick={() => setOffset((o) => o - 30)}
          >
            Previous
          </button>
          <span>
            {offset + 1}–{Math.min(offset + 30, data.total)} of {data.total}
          </span>
          <button
            className="secondary"
            disabled={offset + 30 >= data.total}
            onClick={() => setOffset((o) => o + 30)}
          >
            Next
          </button>
        </div>
      )}
      {selected && (
        <Modal
          title="Review the case"
          variant="dossier"
          onClose={() => !saving && setSelected(null)}
        >
          <div className="dossier-layout">
            <section className="dossier-story">
              <div className="dossier-label">
                <span /> THE STORY, IN THEIR WORDS
              </div>
              <div className="drawer-kicker">{selected.tracking_id}</div>
              <blockquote className="narrative-quote">
                {selected.complaint_text}
              </blockquote>
              <div className="dossier-current">
                <img src={teamIcon(selected.team_id)} alt="" />
                <div>
                  <small>CURRENT DESTINATION</small>
                  <p>{selected.team_name}</p>
                  <p>
                    {selected.issue_label?.split(" :: ").pop() ||
                      "Issue awaiting review"}
                  </p>
                </div>
              </div>
            </section>
            <form onSubmit={save} className="review-form">
              <div className="dossier-label">
                <span /> YOUR JUDGMENT
              </div>
              <h3>Give the story its direction.</h3>
              {selected.issue_status === "unavailable" &&
                selected.status !== "Assigned" && (
                  <button
                    type="button"
                    className="secondary"
                    onClick={retryIssue}
                    disabled={
                      saving ||
                      conflict ||
                      team !== selected.team_id ||
                      issue !== (selected.issue_id || "")
                    }
                  >
                    <RefreshCw size={15} /> Retry issue classification
                  </button>
                )}
              <label>
                Product team
                <select
                  value={team}
                  disabled={saving}
                  onChange={(e) => {
                    setTeam(e.target.value);
                    setIssue("");
                  }}
                >
                  {catalog.teams.map((t) => (
                    <option key={t.id} value={t.id}>
                      {t.name}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                Issue
                <select
                  required
                  value={issue}
                  disabled={saving}
                  onChange={(e) => setIssue(e.target.value)}
                >
                  <option value="">Choose the issue…</option>
                  {catalog.issues
                    .filter((i) => i.team_id === team)
                    .map((i) => (
                      <option key={i.id} value={i.id}>
                        {i.label.split(" :: ").pop()}
                      </option>
                    ))}
                </select>
              </label>
              <label>
                Review note
                <textarea
                  value={note}
                  disabled={saving}
                  onChange={(e) => setNote(e.target.value)}
                  maxLength={500}
                  placeholder="What supports this decision?"
                />
              </label>
              {reviewError && (
                <p className="inline-error" role="alert">
                  {reviewError}
                </p>
              )}
              {conflict && (
                <button
                  type="button"
                  className="secondary"
                  disabled={saving}
                  onClick={async () => {
                    setSaving(true);
                    await reloadDecision();
                    setSaving(false);
                  }}
                >
                  <RefreshCw size={14} /> Reload latest decision
                </button>
              )}
              <button
                disabled={saving || !issue || conflict}
                className="classify-button"
              >
                {saving ? (
                  <LoaderCircle className="spin" size={17} />
                ) : (
                  <Check size={17} />
                )}{" "}
                Save reviewed decision
              </button>
              <p className="muted small">
                The original prediction is preserved in the case history.
              </p>
            </form>
          </div>
        </Modal>
      )}
    </>
  );
}
function Analytics({ version }) {
  const [data, setData] = useState(null),
    [error, setError] = useState("");
  useEffect(() => {
    let live = true;
    const controller = new AbortController();
    setError("");
    api("/analytics", undefined, {
      signal: controller.signal,
      validate: (value) =>
        value &&
        Number.isFinite(value.total) &&
        Array.isArray(value.team_counts) &&
        (value.scope == null || typeof value.scope === "string") &&
        value.team_counts.every(
          (entry) =>
            entry &&
            Number.isFinite(entry.count) &&
            ["team_name", "name", "team_id"].every(
              (key) => entry[key] == null || typeof entry[key] === "string",
            ),
        ),
    })
      .then((value) => live && setData(value))
      .catch((e) => live && e.code !== "aborted" && setError(e.message));
    return () => {
      live = false;
      controller.abort();
    };
  }, [version]);
  const counts = data?.team_counts || {};
  const entries = Array.isArray(counts)
    ? counts.map((t) => [t.team_name || t.name || t.team_id, t.count])
    : Object.entries(counts);
  const total =
    data?.total ??
    data?.totals?.total ??
    entries.reduce((a, [, n]) => a + Number(n), 0);
  return (
    <>
      <PageHeading
        kicker="THE BIG PICTURE"
        title={
          <>
            The stories. <em>The bigger picture.</em>
          </>
        }
        description="A shared perspective on the cases, teams, and decisions in your workspace."
      />
      {data?.scope && (
        <p className="muted small">
          Counts and charts cover {scopeDescription(data.scope)}. Awaiting
          review includes all pending cases.
        </p>
      )}
      {error ? (
        <div className="inline-error" role="alert">
          {error}
        </div>
      ) : !data ? (
        <Loading />
      ) : (
        <>
          <div className="metric-grid">
            <Metric
              label="TOTAL COMPLAINTS"
              value={total}
              foot={
                data.scope ? "Within this record scope" : "In this workspace"
              }
              order={0}
            />
            <Metric
              label="AWAITING REVIEW"
              value={data.pending ?? data.status_counts?.["Under review"] ?? 0}
              foot="Ready for a specialist"
              order={1}
            />
            <Metric
              label="REVIEWED"
              value={data.reviewed ?? data.status_counts?.Assigned ?? 0}
              foot="Confirmed by a reviewer"
              order={2}
            />
            <Metric
              label="ACTIVE TEAMS"
              value={entries.filter(([, n]) => n > 0).length}
              foot="Of 11 product teams"
              order={3}
            />
          </div>
          <section className="panel chart-panel">
            {total ? (
              <TeamDistribution entries={data.team_counts} total={total} />
            ) : (
              <Empty
                icon={Activity}
                title="The picture starts with one case."
                text="Classify a complaint to see actual team distribution and review activity here."
              />
            )}
          </section>
        </>
      )}
    </>
  );
}
function Metric({ label, value, foot, order = 0 }) {
  return (
    <div className="metric panel" style={{ "--metric-order": order }}>
      <div className="metric-signal" aria-hidden="true">
        <i />
        <i />
        <i />
      </div>
      <span>{label}</span>
      <strong>{Number(value).toLocaleString()}</strong>
      <small>{foot}</small>
    </div>
  );
}
const ORBIT_COLORS = [
  "#c7a8ee",
  "#a999d8",
  "#dfc5ef",
  "#b3c0e1",
  "#83b9ba",
  "#c3a987",
  "#a5bfaf",
  "#d7aeb8",
  "#bba5c4",
  "#cfbc9e",
  "#a99cbb",
];
function TeamDistribution({ entries, total }) {
  const [hovered, setHovered] = useState(null),
    [focused, setFocused] = useState(null);
  const active = hovered ?? focused;
  const sum = entries.reduce((n, t) => n + Number(t.count), 0);
  const max = Math.max(...entries.map((t) => Number(t.count)), 1);
  let offset = 0;
  const arcs = entries.map((t, i) => {
    const share = sum ? (Number(t.count) / sum) * 100 : 0;
    const length = Math.max(0, share - Math.min(0.8, share * 0.2));
    const arc = {
      ...t,
      offset,
      length,
      color: ORBIT_COLORS[i % ORBIT_COLORS.length],
    };
    offset += share;
    return arc;
  });
  const current = active === null ? null : arcs[active];
  return (
    <div className="activity-observatory">
      <div className="activity-orbit">
        <h3>Where the stories gather.</h3>
        <p>EVERY ARC IS A PRODUCT TEAM</p>
        <div className={`activity-ring${current ? " has-active" : ""}`}>
          <svg
            viewBox="0 0 200 200"
            role="img"
            aria-label={`Distribution of ${sum} complaints across ${entries.length} teams. Explore each team in the adjacent list.`}
          >
            <circle className="orbit-guide dashed" cx="100" cy="100" r="96" />
            <circle className="orbit-guide" cx="100" cy="100" r="69" />
            {arcs.map(
              (arc, i) =>
                Number(arc.count) > 0 && (
                  <circle
                    key={arc.id || arc.team_id || i}
                    className={`team-arc${active === i ? " is-active" : ""}`}
                    cx="100"
                    cy="100"
                    r="82"
                    pathLength="100"
                    stroke={arc.color}
                    strokeDasharray={`${arc.length} ${100 - arc.length}`}
                    strokeDashoffset={-arc.offset}
                    onPointerEnter={() => setHovered(i)}
                    onPointerLeave={() => setHovered(null)}
                  />
                ),
            )}
          </svg>
          <div className="activity-ring-center">
            <span>{current ? "TEAM VOLUME" : "RECORDED CASES"}</span>
            <strong>{Number(current?.count ?? total).toLocaleString()}</strong>
            <p>
              {current
                ? current.name || current.team_name
                : "One connected workspace"}
            </p>
          </div>
        </div>
        <p className="orbit-hint">Explore an arc. Follow its story.</p>
      </div>
      <div className="team-distribution">
        <div className="distribution-heading">
          <span>PRODUCT TEAM</span>
          <span>CASES</span>
        </div>
        {arcs.map((t, i) => (
          <button
            key={t.id || t.team_id || i}
            className={active === i ? "is-active" : ""}
            onPointerEnter={() => setHovered(i)}
            onPointerLeave={() => setHovered(null)}
            onFocus={() => setFocused(i)}
            onBlur={() => setFocused(null)}
            aria-label={`${t.name || t.team_name}: ${t.count} complaints`}
            style={{ "--team-color": t.color }}
          >
            <img src={teamIcon(t.id || t.team_id)} alt="" loading="lazy" />
            <span className="team-bar-label">
              {t.name || t.team_name}
              <span className="team-bar-track" aria-hidden="true">
                <i style={{ width: `${(Number(t.count) / max) * 100}%` }} />
              </span>
            </span>
            <b>{Number(t.count).toLocaleString()}</b>
          </button>
        ))}
        <p className="distribution-caption">
          Actual recorded cases. Arcs show share of team volume; bars compare
          each team with the busiest.
        </p>
      </div>
    </div>
  );
}
function Track() {
  const [id, setId] = useState(""),
    [data, setData] = useState(null),
    [error, setError] = useState(""),
    [busy, setBusy] = useState(false);
  async function find(e) {
    e.preventDefault();
    setBusy(true);
    setError("");
    setData(null);
    try {
      setData(
        await api("/track/" + encodeURIComponent(id.trim()), undefined, {
          validate: isComplaintRecord,
        }),
      );
    } catch (e2) {
      setError(e2.message);
    } finally {
      setBusy(false);
    }
  }
  return (
    <>
      <PageHeading
        kicker="FOLLOW THE CASE"
        title={
          <>
            A receipt. <em>A way back.</em>
          </>
        }
        description="Your private tracking ID opens the current classification and review status."
      />
      <div className="tracking-layout">
        <form className="panel track-form" onSubmit={find}>
          <div className="track-icon">
            <Search size={28} />
          </div>
          <h2>Find your case</h2>
          <p className="muted">Paste the receipt you saved after submitting.</p>
          <label className="sr-only" htmlFor="receipt">
            Private tracking ID
          </label>
          <input
            id="receipt"
            value={id}
            onChange={(e) => setId(e.target.value)}
            placeholder="CC-…"
            maxLength={80}
            required
          />
          <button className="classify-button" disabled={busy}>
            {busy ? (
              <LoaderCircle className="spin" size={17} />
            ) : (
              <Search size={17} />
            )}{" "}
            Look up case
          </button>
          {error && (
            <p role="alert" className="inline-error">
              {error}
            </p>
          )}
          <small>
            <ShieldCheck size={14} /> Keep your receipt private. It grants
            access to this status.
          </small>
        </form>
        <div className="tracking-result">
          {data ? (
            <div className="panel tracked page-enter">
              <span className="status-pill">
                {data.status === "Routed"
                  ? "Automatically classified"
                  : data.status}
              </span>
              <h2>{data.team_name}</h2>
              <p>
                {data.issue_label?.split(" :: ").pop() ||
                  "Issue awaiting review"}
              </p>
              <div className="timeline">
                <div>
                  <Check size={16} />
                  <span>Complaint received</span>
                </div>
                <div>
                  <Check size={16} />
                  <span>Team suggestion available</span>
                </div>
                <div>
                  {data.status === "Assigned" ? (
                    <Check size={16} />
                  ) : (
                    <LoaderCircle size={16} />
                  )}
                  <span>
                    {data.status === "Assigned"
                      ? "Specialist review completed"
                      : data.status === "Routed"
                        ? "Automatic classification complete"
                        : "Awaiting specialist review"}
                  </span>
                </div>
              </div>
              <p className="muted small">
                No external delivery is confirmed. Complaint text is only
                available in the reviewer workspace.
              </p>
            </div>
          ) : (
            <div className="tracking-empty">
              <div className="tracking-beacon" aria-hidden="true">
                <i />
                <i />
                <ShieldCheck />
              </div>
              <h2>A story worth keeping.</h2>
              <p>
                Your receipt brings you back to the team, issue, and current
                status. The complaint narrative stays in the reviewer workspace.
              </p>
            </div>
          )}
        </div>
      </div>
    </>
  );
}
function Batch({ notify, onChange }) {
  const [file, setFile] = useState(null),
    [columns, setColumns] = useState([]),
    [textCol, setTextCol] = useState(""),
    [refCol, setRefCol] = useState(""),
    [job, setJob] = useState(null),
    [snapshot, setSnapshot] = useState(null),
    [pollRevision, setPollRevision] = useState(0),
    [pollError, setPollError] = useState(""),
    [error, setError] = useState(""),
    [busy, setBusy] = useState(false),
    [reading, setReading] = useState(false),
    [drag, setDrag] = useState(false),
    [receipt, setReceipt] = useState("");
  const input = useRef(null),
    batchRequest = useRef(null),
    fileRevision = useRef(0),
    busyRef = useRef(false),
    mounted = useRef(true),
    onChangeRef = useRef(onChange);
  const state = snapshot?.jobId === job ? snapshot.data : null;
  onChangeRef.current = onChange;
  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      fileRevision.current++;
    };
  }, []);
  useEffect(() => {
    if (!job) return;
    return startBatchPolling({
      load: (signal) =>
        api("/batches/" + encodeURIComponent(job), undefined, {
          signal,
          validate: (value) => isBatchStatus(value, job),
        }),
      onData: (data) => {
        setSnapshot({ jobId: job, data });
        setPollError("");
      },
      onError: (e, { retrying, delayMs }) =>
        setPollError(
          e.message +
            (retrying
              ? ` Retrying in ${delayMs / 1000} seconds.`
              : " Use Refresh status to reconnect."),
        ),
      onComplete: () => onChangeRef.current(),
    });
  }, [job, pollRevision]);
  function loadBatch(id) {
    if (busyRef.current) return;
    const nextJob = id.trim();
    if (!nextJob) return;
    setSnapshot(null);
    setPollError("");
    setError("");
    setJob(nextJob);
    setPollRevision((value) => value + 1);
  }
  async function pick(f) {
    if (!f || busyRef.current) return;
    const revision = ++fileRevision.current;
    setFile(null);
    setSnapshot(null);
    setJob(null);
    setError("");
    setPollError("");
    setColumns([]);
    setTextCol("");
    setRefCol("");
    batchRequest.current = null;
    setReading(true);
    try {
      if (f.size > 10 * 1024 * 1024)
        throw new Error("Please use a file smaller than 10 MB.");
      if (!/\.(csv|xlsx)$/i.test(f.name))
        throw new Error("Please choose a CSV or XLSX file.");
      const cols = /\.csv$/i.test(f.name) ? await readCsvHeader(f) : [];
      if (!mounted.current || revision !== fileRevision.current) return;
      setFile(f);
      setColumns(cols);
      setTextCol(
        cols.find((c) => /narrative|complaint|description|text/i.test(c)) ||
          cols[0] ||
          "",
      );
    } catch (e) {
      if (mounted.current && revision === fileRevision.current)
        setError(e.message);
    } finally {
      if (mounted.current && revision === fileRevision.current)
        setReading(false);
    }
  }
  async function start() {
    if (busyRef.current || reading || !file) return;
    busyRef.current = true;
    setBusy(true);
    setError("");
    setPollError("");
    setSnapshot(null);
    setJob(null);
    // A retry keeps its request ID; changing a file or either column starts a new request.
    if (
      !batchRequest.current ||
      batchRequest.current.file !== file ||
      batchRequest.current.textCol !== textCol ||
      batchRequest.current.refCol !== refCol
    )
      batchRequest.current = { file, textCol, refCol, id: crypto.randomUUID() };
    const request = batchRequest.current;
    try {
      const bytes = new Uint8Array(await request.file.arrayBuffer());
      let binary = "";
      for (let i = 0; i < bytes.length; i += 8192)
        binary += String.fromCharCode(...bytes.subarray(i, i + 8192));
      const d = await api(
        "/batches",
        {
          filename: request.file.name,
          content_base64: btoa(binary),
          text_column: request.textCol || undefined,
          reference_column: request.refCol || undefined,
          request_id: request.id,
        },
        {
          validate: (value) =>
            value && typeof value.id === "string" && value.id.length > 0,
        },
      );
      if (!mounted.current) return;
      setJob(d.id);
      setPollRevision((value) => value + 1);
      notify("Batch queued. Keep the receipt to resume later.");
    } catch (e) {
      if (mounted.current) setError(e.message);
    } finally {
      busyRef.current = false;
      if (mounted.current) setBusy(false);
    }
  }
  async function retry() {
    if (busyRef.current || !job || !state) return;
    busyRef.current = true;
    setBusy(true);
    setError("");
    setPollError("");
    try {
      await api(
        "/batches/" + encodeURIComponent(job) + "/retry",
        {},
        { validate: (value) => value?.id === job },
      );
      if (!mounted.current) return;
      setSnapshot(null);
      setPollRevision((value) => value + 1);
    } catch (e) {
      if (mounted.current) setError(e.message);
    } finally {
      busyRef.current = false;
      if (mounted.current) setBusy(false);
    }
  }
  async function download() {
    if (!state || busyRef.current) return;
    busyRef.current = true;
    setBusy(true);
    setError("");
    try {
      const blob = await api(
        `/batches/${encodeURIComponent(job)}/export`,
        undefined,
        {
          responseType: "blob",
          validate: (value) => value.type.startsWith("text/csv"),
        },
      );
      if (!mounted.current) return;
      const a = document.createElement("a");
      const url = URL.createObjectURL(blob);
      a.href = url;
      a.download = "claricase-batch.csv";
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (e) {
      if (mounted.current) setError(e.message);
    } finally {
      busyRef.current = false;
      if (mounted.current) setBusy(false);
    }
  }
  return (
    <>
      <PageHeading
        kicker="MANY STORIES. ONE PLACE."
        title={
          <>
            Bring the <em>whole inbox.</em>
          </>
        }
        description="Import complaints, follow progress, and keep an outcome for every row."
      />
      <div className="batch-layout">
        <section className="panel upload-panel">
          <div className="panel-top">
            <span>
              <Layers size={16} /> Batch intake
            </span>
            <span className="tiny-tag">MAX 2,000 ROWS</span>
          </div>
          <input
            type="file"
            accept=".csv,.xlsx"
            ref={input}
            className="sr-only"
            tabIndex="-1"
            disabled={busy}
            onChange={(e) => {
              const selectedFile = e.target.files[0];
              e.target.value = "";
              pick(selectedFile);
            }}
          />
          <button
            className={"drop-zone " + (drag ? "dragging" : "")}
            disabled={busy}
            aria-busy={reading}
            onClick={() => input.current.click()}
            onDragOver={(e) => {
              e.preventDefault();
              if (!busyRef.current) setDrag(true);
            }}
            onDragLeave={() => setDrag(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDrag(false);
              pick(e.dataTransfer.files[0]);
            }}
          >
            <span className="upload-portal" aria-hidden="true">
              <i />
              <i />
              <span className="upload-icon">
                <Upload size={30} />
              </span>
            </span>
            <h2>
              {reading
                ? "Reading column names…"
                : file
                  ? file.name
                  : "Drop the stories here."}
            </h2>
            <p>
              {file
                ? `${(file.size / 1024).toFixed(1)} KB \xB7 click to replace`
                : "Drag a CSV or XLSX, or click to browse"}
            </p>
            <small>Up to 10 MB · no uploads until you start</small>
          </button>
          {file && (
            <div className="mapping">
              <label>
                Complaint column
                {columns.length ? (
                  <select
                    value={textCol}
                    disabled={busy}
                    onChange={(e) => setTextCol(e.target.value)}
                  >
                    {columns.map((c) => (
                      <option key={c}>{c}</option>
                    ))}
                  </select>
                ) : (
                  <input
                    value={textCol}
                    disabled={busy}
                    onChange={(e) => setTextCol(e.target.value)}
                    placeholder="Leave blank for automatic detection"
                  />
                )}
              </label>
              <label>
                Reference column (optional)
                <input
                  value={refCol}
                  disabled={busy}
                  onChange={(e) => setRefCol(e.target.value)}
                  placeholder="e.g. case_ref"
                />
              </label>
              <button
                className="classify-button"
                disabled={busy || reading}
                onClick={start}
              >
                {busy ? (
                  <LoaderCircle className="spin" size={18} />
                ) : (
                  <ArrowUpRight size={18} />
                )}{" "}
                Start classification
              </button>
            </div>
          )}
          {error && (
            <p role="alert" className="inline-error">
              {error}
            </p>
          )}
        </section>
        <section className="batch-aside">
          <div className="eyebrow">HOW IT WORKS</div>
          {[
            [
              "01",
              "Map your columns",
              "Tell us where the complaint text lives.",
            ],
            [
              "02",
              "Let the cases move",
              "The background worker saves each row\u2019s outcome.",
            ],
            [
              "03",
              "Pick up anywhere",
              "Use the private batch receipt to recover progress.",
            ],
          ].map(([n, t, d]) => (
            <div className="batch-step" key={n}>
              <span>{n}</span>
              <div>
                <h3>{t}</h3>
                <p>{d}</p>
              </div>
            </div>
          ))}
          <form
            className="resume-form"
            onSubmit={(e) => {
              e.preventDefault();
              loadBatch(receipt);
            }}
          >
            <label htmlFor="batch-receipt">Resume a batch</label>
            <div>
              <input
                id="batch-receipt"
                value={receipt}
                disabled={busy}
                onChange={(e) => setReceipt(e.target.value)}
                placeholder="Private batch receipt"
                required
              />
              <button
                className="icon-button"
                aria-label="Load batch"
                disabled={busy}
              >
                <ArrowRight size={18} />
              </button>
            </div>
          </form>
        </section>
      </div>
      {job && (
        <section className="panel batch-progress">
          <div className="panel-top">
            <span>
              {state?.state ||
                (pollError ? "Status unavailable" : "Loading batch\u2026")}
            </span>
            <button
              className="secondary"
              onClick={download}
              disabled={!state || busy}
            >
              <Download size={15} /> Export outcomes
            </button>
          </div>
          <code>{job}</code>
          <p className="muted small">
            Private receipt · save this to resume after a restart.
          </p>
          {pollError && (
            <p className="inline-error" role="alert">
              {pollError}
            </p>
          )}
          {state && (
            <>
              <progress
                aria-label="Batch classification progress"
                max={state.total || 1}
                value={state.completed}
              />
              <p>
                {state.completed} of {state.total} rows processed
              </p>
            </>
          )}
          <div className="batch-outcomes">
            {state?.results?.map((r, i) => (
              <div key={i}>
                <span>Row {r.row}</span>
                <span>
                  {r.team || r.error || "\u2014"}
                  {r.issue_status === "unavailable"
                    ? " · Issue retry available"
                    : ""}
                </span>
                <span className="status-pill">{r.status}</span>
              </div>
            ))}
          </div>
          <button
            className="secondary"
            disabled={busy}
            onClick={() => loadBatch(job)}
          >
            <RefreshCw size={14} /> Refresh status
          </button>{" "}
          <button
            className="secondary"
            disabled={busy || !state}
            onClick={retry}
          >
            <RefreshCw size={14} /> Retry unfinished rows and unavailable issues
          </button>
        </section>
      )}
    </>
  );
}
function Empty({ icon: Icon, title, text }) {
  return (
    <div className="empty-state">
      <div>
        <Icon size={30} />
      </div>
      <h2>{title}</h2>
      <p>{text}</p>
    </div>
  );
}
function Loading() {
  return (
    <div className="loading">
      <LoaderCircle size={22} className="spin" /> Loading workspace…
    </div>
  );
}
const modalStack = [];
const ModalParentContext = createContext(null);
let bodyOverflowBeforeModals;

function Modal({
  title,
  onClose,
  children,
  variant = "",
  className = "",
  headerContent,
}) {
  const ref = useRef(null);
  const closeRef = useRef(onClose);
  const modalId = useId();
  const parentModal = useContext(ModalParentContext);
  const parentId = parentModal?.id;
  const depth = (parentModal?.depth ?? -1) + 1;
  const titleId = `${modalId}-title`;
  closeRef.current = onClose;

  useEffect(() => {
    const previous = document.activeElement;
    const element = ref.current;
    const entry = { id: modalId, parentId, element };
    const isTopmost = () => modalStack.at(-1) === entry;
    if (!modalStack.length) {
      bodyOverflowBeforeModals = document.body.style.overflow;
      document.body.style.overflow = "hidden";
    }
    // Child effects can mount before their enclosing dialog's effect.
    const childIndex = modalStack.findIndex(
      (modal) => modal.parentId === modalId || element.contains(modal.element),
    );
    if (childIndex < 0) modalStack.push(entry);
    else modalStack.splice(childIndex, 0, entry);

    function focusableElements() {
      return [
        ...element.querySelectorAll(
          "button,input,select,textarea,a[href],[tabindex]",
        ),
      ].filter(
        (node) =>
          !node.matches(":disabled") &&
          node.tabIndex >= 0 &&
          !node.closest("[inert]") &&
          node.getClientRects().length > 0,
      );
    }
    if (isTopmost()) {
      const search = element.querySelector(
        'input[aria-label="Search workspace"]',
      );
      (search || focusableElements()[0] || element).focus();
    }
    function trap(e) {
      if (!isTopmost()) return;
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        e.stopImmediatePropagation();
        closeRef.current();
      }
      if (e.key === "Tab") {
        const focus = focusableElements();
        if (!focus.length) {
          e.preventDefault();
          element.focus();
        } else if (!element.contains(document.activeElement)) {
          e.preventDefault();
          (e.shiftKey ? focus.at(-1) : focus[0]).focus();
        } else if (
          e.shiftKey &&
          (document.activeElement === focus[0] ||
            document.activeElement === element)
        ) {
          e.preventDefault();
          focus.at(-1).focus();
        } else if (!e.shiftKey && document.activeElement === focus.at(-1)) {
          e.preventDefault();
          focus[0].focus();
        }
      }
    }
    document.addEventListener("keydown", trap);
    return () => {
      const wasTopmost = isTopmost();
      const index = modalStack.indexOf(entry);
      if (index >= 0) modalStack.splice(index, 1);
      if (!modalStack.length) {
        document.body.style.overflow = bodyOverflowBeforeModals;
        bodyOverflowBeforeModals = undefined;
      }
      document.removeEventListener("keydown", trap);
      if (wasTopmost) {
        const remaining = modalStack.at(-1)?.element;
        if (
          previous?.isConnected &&
          (!remaining || remaining.contains(previous))
        ) {
          previous.focus({ preventScroll: true });
        } else if (remaining?.isConnected) {
          remaining.focus({ preventScroll: true });
        }
      }
    };
  }, [modalId, parentId]);

  // A view switch can remove its focused menu item while this dialog stays open.
  useEffect(() => {
    const element = ref.current;
    if (!element || modalStack.at(-1)?.id !== modalId) return;
    if (!element.contains(document.activeElement)) {
      (element.querySelector(":scope > header button") || element).focus();
    }
  }, [title, children, modalId]);

  return createPortal(
    <ModalParentContext.Provider value={{ id: modalId, depth }}>
      <div
        className={`modal-portal experience${parentId ? " is-nested" : ""}${variant ? ` is-${variant}` : ""} ${className}`}
        style={{ "--modal-depth": depth }}
      >
        <div
          className="modal-backdrop"
          onMouseDown={(e) => {
            if (
              e.target === e.currentTarget &&
              modalStack.at(-1)?.id === modalId
            ) {
              closeRef.current();
            }
          }}
        >
          <section
            className="modal"
            ref={ref}
            role="dialog"
            aria-modal="true"
            aria-labelledby={titleId}
            tabIndex={-1}
          >
            <div className="workspace-glass-frame" aria-hidden="true">
              <i />
              <i />
              <i />
            </div>
            <header>
              <h2
                id={titleId}
                className={headerContent ? "sr-only" : undefined}
              >
                {title}
              </h2>
              {headerContent}
              <button
                className="icon-button"
                onClick={onClose}
                aria-label="Close dialog"
              >
                <X size={20} />
              </button>
            </header>
            {children}
          </section>
        </div>
      </div>
    </ModalParentContext.Provider>,
    document.body,
  );
}
export { Analytics, Batch, Modal, Queue, ResultCard, Teams, Track };
