import React, { useEffect, useRef, useState } from "react";
import {
  ArrowRight,
  ArrowUpRight,
  Command,
  Orbit,
  Pause,
  Play,
} from "lucide-react";
import { Modal } from "./WorkspacePanels";
import { overviewResource } from "./workspaceOverview.js";
import { teamIcon, teamShortName } from "./teamArt.js";

const isCount = (value) => Number.isFinite(value) && value >= 0;

export default function WorkspaceShell({
  page,
  pages,
  onNavigate,
  onClose,
  onExitStart,
  version,
  catalog,
  connected,
  motion,
  onMotion,
  children,
}) {
  const [leaving, setLeaving] = useState(false);
  const [overview, setOverview] = useState(
    () => overviewResource.read(version)?.data ?? null,
  );
  const [overviewFailed, setOverviewFailed] = useState(false);
  const [overviewAttempt, setOverviewAttempt] = useState(0);
  const timer = useRef(null);
  const exitAnimation = useRef(null);
  const closing = useRef(false);
  // Reuse the most recent real snapshot while a refresh runs. The cache is
  // invalidated by a saved case/review and refreshed after thirty seconds.
  useEffect(() => {
    if (page !== "menu") return;
    let active = true;
    setOverview(overviewResource.read(version)?.data ?? null);
    setOverviewFailed(false);
    overviewResource
      .load(version, overviewAttempt > 0)
      .then((value) => {
        if (active) setOverview(value);
      })
      .catch(() => {
        if (active) setOverviewFailed(true);
      });
    return () => {
      active = false;
    };
  }, [page, overviewAttempt, version]);
  const scroll = useRef(null);
  const current = pages.find(([id]) => id === page);
  const index = pages.findIndex(([id]) => id === page);
  const title =
    current?.[1] || (page === "menu" ? "The workspace" : "Inside the decision");
  useEffect(
    () => () => {
      clearTimeout(timer.current);
      exitAnimation.current?.cancel();
    },
    [],
  );
  useEffect(() => {
    scroll.current?.scrollTo({ top: 0 });
    const frame = requestAnimationFrame(() => {
      const heading = scroll.current?.querySelector("h1");
      if (heading) {
        heading.tabIndex = -1;
        heading.focus({ preventScroll: true });
      }
    });
    return () => cancelAnimationFrame(frame);
  }, [page]);
  function close() {
    if (closing.current) return;
    closing.current = true;
    const panel = scroll.current?.closest('[role="dialog"]');
    if (
      !motion ||
      matchMedia("(prefers-reduced-motion: reduce)").matches ||
      !panel?.animate
    ) {
      onClose();
      return;
    }
    // Capture the current entrance pose, so closing early reverses smoothly.
    const from = getComputedStyle(panel);
    exitAnimation.current = panel.animate(
      [
        { opacity: from.opacity, transform: from.transform },
        { opacity: 0, transform: "translate3d(0, 18px, -45px) rotateX(1deg)" },
      ],
      { duration: 240, easing: "cubic-bezier(.4,0,.6,1)", fill: "forwards" },
    );
    setLeaving(true);
    onExitStart?.();
    let finished = false;
    const finish = () => {
      if (finished) return;
      finished = true;
      clearTimeout(timer.current);
      onClose();
    };
    exitAnimation.current.finished.then(finish).catch(() => {});
    // Animation completion owns unmounting; the fallback handles interruption.
    timer.current = setTimeout(finish, 400);
  }
  return (
    <Modal
      title={title}
      onClose={close}
      variant="workspace"
      className={leaving ? "workspace-leaving" : ""}
      headerContent={
        <div className="ws-topline">
          <button
            className="ws-wordmark"
            onClick={() => onNavigate("menu")}
            aria-label="Workspace overview"
          >
            <Orbit size={25} />
            <span>
              ClariCase<small>THE WORKSPACE</small>
            </span>
          </button>
          <span className="ws-breadcrumb">
            Case intelligence <i>/</i> {title}
          </span>
          <button
            className="ws-motion"
            onClick={onMotion}
            aria-label={
              motion
                ? "Pause workspace animation"
                : "Resume workspace animation"
            }
          >
            {motion ? <Pause size={14} /> : <Play size={14} />}
            <span>Motion {motion ? "on" : "off"}</span>
          </button>
        </div>
      }
    >
      <div className="ws-shell">
        <aside className="ws-rail">
          <div className="ws-rail-label">YOUR PERSPECTIVE</div>
          <nav aria-label="Workspace sections">
            <button
              className={page === "menu" ? "is-current" : ""}
              aria-current={page === "menu" ? "page" : undefined}
              onClick={() => onNavigate("menu")}
            >
              <span className="ws-nav-index">00</span>
              <span>Overview</span>
              <ArrowUpRight size={15} />
            </button>
            {pages.map(([id, name, , Icon], i) => (
              <button
                key={id}
                className={page === id ? "is-current" : ""}
                aria-current={page === id ? "page" : undefined}
                onClick={() => onNavigate(id)}
              >
                <span className="ws-nav-index">0{i + 1}</span>
                <Icon size={16} />
                <span>{name}</span>
              </button>
            ))}
          </nav>
          <div className="ws-rail-foot">
            <div className="ws-seal" aria-hidden="true">
              <Orbit size={34} />
            </div>
            <p>
              Every story.
              <br />
              <em>A considered direction.</em>
            </p>
            <span
              className={`ws-connection${connected ? " is-connected" : ""}`}
            >
              <i />
              {connected ? "SERVICE CONNECTED" : "SERVICE UNAVAILABLE"}
            </span>
            <button onClick={close}>
              <ArrowRight size={14} /> Return to the experience
            </button>
          </div>
        </aside>
        <div className="ws-scroll" ref={scroll}>
          <div className={`ws-page ws-page-${page}`} key={page}>
            {page === "menu" ? (
              <>
                <Overview
                  overview={overview}
                  failed={overviewFailed}
                  onRetry={() => setOverviewAttempt((attempt) => attempt + 1)}
                  catalog={catalog}
                  onNavigate={onNavigate}
                />
                <div className="ws-section-label">
                  <span>CHOOSE YOUR NEXT MOVE</span>
                  <span>
                    05 WAYS IN <ArrowRight size={13} />
                  </span>
                </div>
                <div className="ws-destinations">
                  {pages.map(([id, name, description, Icon], i) => (
                    <button
                      key={id}
                      onClick={() => onNavigate(id)}
                      style={{ "--entry": i }}
                    >
                      <span className="ws-destination-top">
                        <span>0{i + 1}</span>
                        <ArrowUpRight size={19} />
                      </span>
                      <div
                        className={`ws-miniature miniature-${id}`}
                        aria-hidden="true"
                      >
                        {id === "teams" ? (
                          // The directory is the teams themselves: three of
                          // their Blender objects instead of a line icon.
                          ["T03", "T06", "T11"].map((team) => (
                            <img
                              key={team}
                              src={teamIcon(team)}
                              alt=""
                              decoding="async"
                            />
                          ))
                        ) : (
                          <>
                            <i />
                            <i />
                            <Icon size={31} />
                          </>
                        )}
                      </div>
                      <h2>{name}</h2>
                      <p>{description}</p>
                      {id === "queue" && isCount(overview?.pending) && (
                        <span className="ws-destination-live">
                          {overview.pending.toLocaleString()} awaiting review
                        </span>
                      )}
                      {id === "activity" && isCount(overview?.total) && (
                        <span className="ws-destination-live">
                          {overview.total.toLocaleString()} cases recorded
                        </span>
                      )}
                      {id === "teams" && (
                        <span className="ws-destination-live">
                          {catalog.issues.length} issue categories
                        </span>
                      )}
                      <span className="ws-destination-open">
                        Explore <ArrowRight size={13} />
                      </span>
                    </button>
                  ))}
                </div>
                <footer className="ws-overview-foot">
                  <span>DESIGNED AROUND THE STORY.</span>
                  <span>
                    <Command size={12} /> K <i>to jump anywhere</i>
                  </span>
                </footer>
              </>
            ) : (
              <>
                <div className="ws-page-chapter">
                  <span>
                    THE WORKSPACE / {index < 0 ? "CASE" : `0${index + 1}`}
                  </span>
                  <span>
                    {current?.[2] || "The reasoning behind the result."}
                  </span>
                </div>
                {children}
              </>
            )}
          </div>
        </div>
      </div>
    </Modal>
  );
}

// The workspace opens on where the work stands, not on a second landing
// page: live counts from the case store and the teams as their own objects.
function Overview({ overview, failed, onRetry, catalog, onNavigate }) {
  const counts = new Map(
    (overview?.team_counts ?? []).map((team) => [team.id, team]),
  );
  const destinations = catalog.teams.length
    ? catalog.teams
    : Array.from({ length: 11 }, (_, i) => ({
        id: `T${String(i + 1).padStart(2, "0")}`,
      }));
  const teams = destinations.map((team) => ({
    ...team,
    ...counts.get(team.id),
  }));
  const busiest = Math.max(1, ...teams.map((team) => team.count ?? 0));
  const figure = (value) =>
    isCount(value) ? value.toLocaleString() : overview || failed ? "—" : "…";
  const confidence = Number.isFinite(overview?.average_confidence)
    ? `${Math.round(overview.average_confidence * 100)}%`
    : figure(null);
  const shortName = (team) =>
    teamShortName(
      team.id,
      (
        team.name ||
        catalog.teams.find((entry) => entry.id === team.id)?.name ||
        team.id
      ).replace(/\s+Team$/, ""),
    );
  return (
    <section className="ws-ops" aria-busy={!overview && !failed}>
      <div className="ws-ops-heading">
        <div className="ws-kicker">
          <span /> TODAY IN THE WORKSPACE
        </div>
        <h1>
          Where the work <em>stands.</em>
        </h1>
        <p role={failed ? "status" : undefined}>
          {failed
            ? "Live counts are unavailable right now. Retry to refresh the overview."
            : "Counts cover the newest 50,000 cases. Awaiting review includes all unresolved cases."}
        </p>
        {failed && (
          <button className="ws-ops-retry" onClick={onRetry}>
            Retry live counts
          </button>
        )}
        <button className="ws-primary" onClick={() => onNavigate("queue")}>
          Enter the review queue <ArrowUpRight size={19} />
        </button>
      </div>
      <dl className="ws-ops-figures">
        <div className="is-lead">
          <dt>Awaiting review</dt>
          <dd>{figure(overview?.pending)}</dd>
        </div>
        <div>
          <dt>Routed automatically</dt>
          <dd>{figure(overview?.automatic)}</dd>
        </div>
        <div>
          <dt>Reviewed by a specialist</dt>
          <dd>{figure(overview?.reviewed)}</dd>
        </div>
        <div>
          <dt>Average team confidence</dt>
          <dd>{confidence}</dd>
        </div>
      </dl>
      {teams.length > 0 && (
        <div className="ws-ops-teams">
          <div className="ws-section-label">
            <span>TEAM CASE VOLUMES</span>
            <button onClick={() => onNavigate("teams")}>
              Team directory <ArrowRight size={13} />
            </button>
          </div>
          <ol>
            {teams.map((team, i) => (
              <li key={team.id} style={{ "--entry": i }}>
                <img src={teamIcon(team.id)} alt="" decoding="async" />
                <span className="ws-ops-team-name">{shortName(team)}</span>
                <span className="ws-ops-team-count">{figure(team.count)}</span>
                <i style={{ "--share": (team.count ?? 0) / busiest }} />
              </li>
            ))}
          </ol>
        </div>
      )}
    </section>
  );
}
