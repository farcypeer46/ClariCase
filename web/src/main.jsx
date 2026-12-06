import React, { useEffect, useMemo, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { createPortal } from "react-dom";
import {
  ArrowUpRight,
  ArrowRight,
  ArrowLeft,
  X,
  Search,
  Plus,
  Check,
  Copy,
  Orbit,
  Layers,
  Inbox,
  Activity,
  ShieldCheck,
  Volume2,
  VolumeX,
  Pause,
  Play,
  MoveUpRight,
  Grip,
  LoaderCircle,
  Command,
} from "lucide-react";
import SignalScene from "./SignalScene";
import {
  Queue,
  Analytics,
  Track,
  Batch,
  Teams,
  Modal,
  ResultCard,
} from "./WorkspacePanels";
import "./style.css";
import "./workspace.css";
import "./workspace-luxe.css";
import WorkspaceShell from "./WorkspaceShell";
import { preloadOverview } from "./workspaceOverview.js";
import { teamIcon } from "./teamArt.js";
import {
  api,
  validateCatalog,
  validateComplaintResponse,
  validateHealth,
} from "./api.js";
import ErrorBoundary from "./ErrorBoundary.jsx";
import {
  DecodeText,
  SceneLoader,
  LensCursor,
  ObjectHandoff,
} from "./ExperienceEffects.jsx";
import { createExperienceSound } from "./experienceSound.js";
import { validateAtlasActivity } from "./experienceMotion.js";
import "./immersive.css";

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
const EXAMPLES = [
  {
    name: "The unexpected fee",
    category: "A credit card story",
    text: "I paid my credit card balance on time, but the bank charged me a late payment fee. I contacted customer support twice and the fee still has not been reversed.",
  },
  {
    name: "The missing mortgage payment",
    category: "A mortgage story",
    text: "My mortgage servicer received my monthly payment on time, but has not credited it to my loan. My bank statement shows the money was withdrawn. The servicer charged a late fee and sent a past-due notice despite two calls to resolve it.",
  },
  {
    name: "The unfamiliar account",
    category: "A credit report story",
    text: "An account that I never opened is appearing on my credit report. I disputed the information with the credit bureau, but the account remains and is affecting my credit score.",
  },
  {
    name: "The missing transfer",
    category: "A money transfer story",
    text: "I sent a money transfer to a family member. The money left my account but the recipient has not received it. The transfer company has not been able to explain where the funds are.",
  },
];
const PAGES = [
  ["queue", "Review queue", "A second pair of eyes.", Inbox],
  ["batch", "Batch intake", "Bring the whole inbox.", Layers],
  ["activity", "Activity", "See the stories add up.", Activity],
  ["teams", "Team directory", "Every issue. Every destination.", Orbit],
  ["track", "Track a case", "Pick up where you left off.", Search],
];
const draftRecovery = { text: "", request: null };
function Mark() {
  return (
    <svg viewBox="0 0 42 42" fill="none" aria-hidden="true">
      <path
        d="M30 8C18-1 2 10 7 24c4 12 21 14 28 2M31 14c-9-6-18 1-16 9 2 8 13 10 19 4"
        stroke="currentColor"
        strokeWidth="2"
      />
      <path d="M22 21h16m-5-5 5 5-5 5" stroke="currentColor" strokeWidth="2" />
    </svg>
  );
}
function Magnetic({ children, className = "", ...props }) {
  return (
    <button
      {...props}
      className={"magnetic " + className}
      onPointerMove={(e) => {
        if (e.pointerType === "touch") return;
        const r = e.currentTarget.getBoundingClientRect();
        e.currentTarget.style.setProperty(
          "--pull-x",
          `${(e.clientX - r.left - r.width / 2) * 0.12}px`,
        );
        e.currentTarget.style.setProperty(
          "--pull-y",
          `${(e.clientY - r.top - r.height / 2) * 0.12}px`,
        );
      }}
      onPointerLeave={(e) => {
        e.currentTarget.style.setProperty("--pull-x", "0px");
        e.currentTarget.style.setProperty("--pull-y", "0px");
      }}
    >
      {children}
    </button>
  );
}
function SplitTitle({ lines, className = "" }) {
  return (
    <h1 tabIndex={-1} className={"kinetic-title " + className}>
      {lines.map((line, i) => (
        <span className="line-mask" key={i}>
          <span style={{ "--line-index": i }}>{line}</span>
        </span>
      ))}
    </h1>
  );
}
function App() {
  const [phase, setPhase] = useState("arrival");
  const [scenePhase, setScenePhase] = useState("arrival");
  const [navigating, setNavigating] = useState(false);
  const [nativeEntry, setNativeEntry] = useState(false);
  const [scrolled, setScrolled] = useState(false);
  const [catalog, setCatalog] = useState({ teams: [], issues: [] });
  const [health, setHealth] = useState(null);
  const [connectionError, setConnectionError] = useState("");
  const [text, setTextState] = useState(() => draftRecovery.text);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [selectedTeam, setSelectedTeam] = useState(null);
  const [hoveredIssueId, setHoveredIssueId] = useState(null);
  const [selectedIssueId, setSelectedIssueId] = useState(null);
  const [overlay, setOverlay] = useState(null);
  const [workspaceClosing, setWorkspaceClosing] = useState(false);
  const [palette, setPalette] = useState(false);
  const [query, setQuery] = useState("");
  const [toast, setToast] = useState("");
  const [version, setVersion] = useState(0);
  const [examplesOpen, setExamplesOpen] = useState(false);
  const [motion, setMotion] = useState(
    () => !window.matchMedia("(prefers-reduced-motion: reduce)").matches,
  );
  const [sound, setSound] = useState(false);
  const [volume, setVolume] = useState(0.32);
  const [sceneLoad, setSceneLoad] = useState({
    progress: 0,
    ready: false,
    degraded: false,
  });
  const [journey, setJourney] = useState(0);
  const [chapterArrived, setChapterArrived] = useState(true);
  const [activity, setActivity] = useState(null);
  const [activityStale, setActivityStale] = useState(false);
  const [handoff, setHandoff] = useState(null);
  const [queueReceipt, setQueueReceipt] = useState("");
  const request = useRef(draftRecovery.request),
    transition = useRef(null),
    navigationLock = useRef(false),
    navigationRevision = useRef(0),
    timer = useRef(null),
    compose = useRef(null),
    audio = useRef(null),
    soundEnabled = useRef(false),
    ambient = useRef(null),
    audioSignal = useRef(null),
    loadController = useRef(null),
    submissionController = useRef(null),
    mounted = useRef(true),
    busyRef = useRef(false);
  function setText(value) {
    draftRecovery.text = value;
    setTextState(value);
    audio.current?.tick();
  }
  function rememberRequest(value) {
    request.current = value;
    draftRecovery.request = value;
  }
  const teams = catalog.teams.length
    ? catalog.teams
    : SHORT.map((name, i) => ({
        id: `T${String(i + 1).padStart(2, "0")}`,
        name,
      }));
  const selected = teams.find((t) => t.id === selectedTeam);
  const selectedIssue = catalog.issues.find(
    (i) => i.id === selectedIssueId && i.team_id === selectedTeam,
  );
  const activeIssueId = hoveredIssueId || selectedIssueId;
  const interactionLocked = busy;
  const shortName = (id) =>
    SHORT[Number(id?.slice(1)) - 1] ||
    teams.find((t) => t.id === id)?.name ||
    "Product team";
  const issue = result?.record?.issue_label?.split(" :: ").pop();
  const wordCount = text.trim().split(/\s+/).filter(Boolean).length;
  const draftSignal = Math.min(wordCount / 55, 1);
  audioSignal.current = {
    phase,
    draftSignal,
    workspaceOpen: Boolean(overlay || palette),
  };
  const needsReview =
    result?.record?.status === "Under review" || !result?.record?.issue_id;
  // The model's own ranked team alternatives drive the result scene's light.
  const resultAlternatives = useMemo(
    () =>
      result?.prediction?.top_k ||
      result?.record?.prediction_metadata?.original_prediction?.top_k ||
      [],
    [result],
  );
  function notify(message) {
    setToast(message);
    clearTimeout(timer.current);
    timer.current = setTimeout(() => setToast(""), 4000);
  }
  function tone() {
    audio.current?.navigate();
  }
  function toggleSound() {
    const enable = !soundEnabled.current;
    if (enable && !audio.current) {
      const Context = window.AudioContext || window.webkitAudioContext;
      if (!Context) {
        notify("Sound is unavailable in this browser.");
        return;
      }
      try {
        audio.current = createExperienceSound(Context);
        audio.current.volume(volume);
      } catch {
        notify("Sound is unavailable in this browser.");
        return;
      }
    }
    soundEnabled.current = enable;
    audio.current?.enable(enable);
    setSound(enable);
  }
  async function load() {
    loadController.current?.abort();
    const controller = new AbortController();
    loadController.current = controller;
    try {
      const [h, c] = await Promise.all([
        api("/health", undefined, {
          signal: controller.signal,
          validate: validateHealth,
        }),
        api("/catalog", undefined, {
          signal: controller.signal,
          validate: validateCatalog,
        }),
      ]);
      if (!mounted.current || loadController.current !== controller) return;
      setHealth(h);
      setCatalog(c);
      setConnectionError("");
    } catch (e) {
      if (
        !mounted.current ||
        loadController.current !== controller ||
        e.code === "aborted"
      )
        return;
      setHealth(null);
      setConnectionError(e.message);
      controller.abort();
    }
  }
  useEffect(() => {
    mounted.current = true;
    load();
    return () => {
      mounted.current = false;
      loadController.current?.abort();
      submissionController.current?.abort();
      clearTimeout(timer.current);
      navigationRevision.current += 1;
      transition.current?.skipTransition();
      soundEnabled.current = false;
      audio.current?.dispose();
    };
  }, []);
  useEffect(() => {
    document.documentElement.dataset.motion = motion ? "on" : "off";
    if (!motion) transition.current?.skipTransition();
  }, [motion]);
  useEffect(() => {
    let frame = 0;
    const update = () => {
      if (frame) return;
      frame = requestAnimationFrame(() => {
        setScrolled(window.scrollY > 12);
        frame = 0;
      });
    };
    update();
    window.addEventListener("scroll", update, { passive: true });
    return () => {
      window.removeEventListener("scroll", update);
      cancelAnimationFrame(frame);
    };
  }, []);
  useEffect(() => {
    setHoveredIssueId(null);
    setSelectedIssueId(null);
  }, [selectedTeam]);
  useEffect(() => {
    audio.current?.scene(Boolean(overlay || palette));
  }, [overlay, palette]);
  useEffect(() => {
    const update = () => audio.current?.visibility();
    document.addEventListener("visibilitychange", update);
    return () => document.removeEventListener("visibilitychange", update);
  }, []);
  useEffect(() => {
    if (phase !== "atlas" || overlay || palette) return;
    let stopped = false,
      timer,
      controller;
    const refresh = async () => {
      clearTimeout(timer);
      if (document.hidden || stopped) return;
      controller?.abort();
      controller = new AbortController();
      try {
        const data = await api("/atlas-activity", undefined, {
          signal: controller.signal,
          validate: validateAtlasActivity,
        });
        if (!stopped) {
          setActivity(data);
          setActivityStale(false);
        }
      } catch (e) {
        if (!stopped && e.code !== "aborted") setActivityStale(true);
      } finally {
        if (!stopped) timer = setTimeout(refresh, 30000);
      }
    };
    const visibility = () => {
      if (document.hidden) {
        clearTimeout(timer);
        controller?.abort();
      } else refresh();
    };
    refresh();
    document.addEventListener("visibilitychange", visibility);
    return () => {
      stopped = true;
      clearTimeout(timer);
      controller?.abort();
      document.removeEventListener("visibilitychange", visibility);
    };
  }, [phase, version, overlay, palette]);
  useEffect(() => {
    if (!motion) {
      setChapterArrived(true);
      setHandoff(null);
    }
  }, [motion]);
  useEffect(() => {
    const m = window.matchMedia("(prefers-reduced-motion: reduce)");
    const change = () => setMotion(!m.matches);
    m.addEventListener("change", change);
    return () => m.removeEventListener("change", change);
  }, []);
  useEffect(() => {
    function key(e) {
      if ((e.metaKey || e.ctrlKey) && e.key === "k") {
        e.preventDefault();
        if (navigationLock.current) return;
        if (document.querySelectorAll('[role="dialog"]').length > 1) return;
        setOverlay(null);
        setPalette((v) => !v);
      }
    }
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, []);
  const firstView = useRef(true);
  useEffect(() => {
    if (firstView.current) {
      firstView.current = false;
      return;
    }
    if (overlay || palette) return;
    const frame = requestAnimationFrame(() => {
      if (document.querySelector('[role="dialog"]')) return;
      const target =
        phase === "compose"
          ? compose.current
          : document.querySelector(".chapter h1");
      target?.focus({ preventScroll: true });
    });
    return () => cancelAnimationFrame(frame);
  }, [phase]);
  useEffect(() => {
    if (phase !== "atlas" || !selectedTeam || overlay || palette) return;
    const frame = requestAnimationFrame(() => {
      if (document.querySelector('[role="dialog"]')) return;
      document
        .querySelector(".atlas-detail h2")
        ?.focus({ preventScroll: true });
      const scene = document.querySelector(".signal-scene.phase-atlas");
      const bounds = scene?.getBoundingClientRect();
      if (bounds && bounds.height > window.innerHeight + 1) {
        const mobile = bounds.width < 700;
        window.scrollTo({
          top: Math.max(
            0,
            bounds.top +
              window.scrollY +
              bounds.height * (mobile ? 0.375 : 0.51) -
              window.innerHeight * 0.5,
          ),
          behavior: motion ? "smooth" : "auto",
        });
      }
    });
    return () => cancelAnimationFrame(frame);
  }, [phase, selectedTeam]);
  useEffect(() => {
    if (phase !== "atlas" || !selectedTeam || overlay || palette) return;
    const escape = (event) => {
      if (event.key !== "Escape" || document.querySelector('[role="dialog"]'))
        return;
      event.preventDefault();
      closeTeam();
    };
    window.addEventListener("keydown", escape);
    return () => window.removeEventListener("keydown", escape);
  }, [phase, selectedTeam, overlay, palette]);
  useEffect(() => {
    if (!examplesOpen) return;
    const frame = requestAnimationFrame(() => {
      document.getElementById("sample-stories")?.scrollIntoView({
        behavior: motion ? "smooth" : "auto",
        block: "nearest",
      });
    });
    return () => cancelAnimationFrame(frame);
  }, [examplesOpen]);
  function go(next, internal = false, team = null) {
    if (busyRef.current && !internal) return;
    const revision = ++navigationRevision.current;
    // The live canvas stays mounted. Text enters as the same camera arrives;
    // a new click retargets from its current position instead of locking input.
    setJourney(revision);
    setChapterArrived(!motion || internal || next === phase);
    setNavigating(motion && !internal);
    setNativeEntry(false);
    setScenePhase(next);
    setPhase(next);
    setSelectedTeam(team);
    setHoveredIssueId(null);
    setSelectedIssueId(null);
    setError("");
    window.scrollTo({ top: 0, behavior: "auto" });
    setScrolled(false);
    tone();
  }
  function enterQueue() {
    if (!result || !needsReview) {
      openWorkspace("queue");
      return;
    }
    const anchor = document.querySelector(".result-destination");
    const rect = anchor?.getBoundingClientRect();
    setQueueReceipt(result.record.tracking_id);
    if (motion && rect) {
      const position = anchor.dataset.objectPosition?.split(",").map(Number);
      setHandoff({
        receipt: result.record.tracking_id,
        src: teamIcon(result.record.team_id),
        from:
          position?.length === 3
            ? { x: position[0], y: position[1], size: position[2] }
            : { x: rect.x + rect.width / 2, y: rect.y - 150, size: 180 },
      });
    }
    setOverlay("queue");
    setPalette(false);
    tone();
  }
  function hoverIssue(id) {
    if (navigationLock.current) return;
    const focusedId =
      document.activeElement?.closest("[data-issue-id]")?.dataset.issueId;
    const next = id ?? focusedId ?? null;
    if (
      next === null ||
      catalog.issues.some((i) => i.id === next && i.team_id === selectedTeam)
    )
      setHoveredIssueId(next);
  }
  function selectIssue(id) {
    if (navigationLock.current) return;
    if (!catalog.issues.some((i) => i.id === id && i.team_id === selectedTeam))
      return;
    setSelectedIssueId(id);
    setHoveredIssueId(null);
  }
  function closeTeam() {
    if (navigationLock.current) return;
    setSelectedTeam(null);
    requestAnimationFrame(() => {
      document
        .querySelector(".atlas-heading h1")
        ?.focus({ preventScroll: true });
      const bounds = document
        .querySelector(".signal-scene.phase-atlas")
        ?.getBoundingClientRect();
      if (bounds && bounds.height > window.innerHeight + 1) {
        window.scrollTo({
          top: Math.max(0, bounds.top + window.scrollY),
          behavior: motion ? "smooth" : "auto",
        });
      }
    });
  }
  function newCase() {
    if (busyRef.current || navigationLock.current) return;
    setText("");
    setResult(null);
    rememberRequest(null);
    setExamplesOpen(false);
    go("compose");
  }
  function openWorkspace(page = "menu") {
    setQueueReceipt("");
    if (navigationLock.current) return;
    setWorkspaceClosing(false);
    setOverlay(page);
    setPalette(false);
    tone();
  }
  async function classify(e) {
    e.preventDefault();
    if (busyRef.current || navigationLock.current) return;
    if (!health) {
      setError("Reconnect to the classification service before submitting.");
      return;
    }
    if (text.trim().split(/\s+/).filter(Boolean).length < 5) {
      setError("Tell us a little more. Use at least five words.");
      compose.current?.focus();
      return;
    }
    busyRef.current = true;
    setBusy(true);
    setError("");
    setResult(null);
    if (!request.current || request.current.text !== text)
      rememberRequest({ text, id: crypto.randomUUID() });
    const controller = new AbortController();
    submissionController.current = controller;
    go("processing", true);
    try {
      const data = await api(
        "/complaints",
        { text, request_id: request.current.id },
        { signal: controller.signal, validate: validateComplaintResponse },
      );
      if (!mounted.current || submissionController.current !== controller)
        return;
      setResult(data);
      setVersion((v) => v + 1);
      go("result", true);
      audio.current?.reveal(data.record.team_id);
      if (data.replayed)
        notify("Opened the existing case for this submission.");
    } catch (e) {
      if (!mounted.current || submissionController.current !== controller)
        return;
      go("compose", true);
      setError(
        e.code === "aborted" || e.code === "timeout"
          ? `${e.code === "timeout" ? "The request timed out." : "Stopped waiting for the response."} Your draft is ready to edit. The submitted case may still finish saving. Retry the same text to recover its result without creating a second case.`
          : e.message,
      );
    } finally {
      if (submissionController.current === controller) {
        submissionController.current = null;
        busyRef.current = false;
        if (mounted.current) setBusy(false);
      }
    }
  }
  function cancelClassification() {
    submissionController.current?.abort();
  }
  function example(ex) {
    if (busyRef.current || navigationLock.current) return;
    setText(ex.text);
    setError("");
    setResult(null);
    rememberRequest(null);
    setExamplesOpen(false);
    // Opening the samples scrolled them into view; once they close, return
    // to the top so the title isn't left clipped under the header.
    compose.current?.focus({ preventScroll: true });
    window.scrollTo({ top: 0, behavior: motion ? "smooth" : "auto" });
    tone();
  }
  async function copyReceipt() {
    try {
      await navigator.clipboard.writeText(result.record.tracking_id);
      notify("Private tracking receipt copied.");
    } catch {
      notify("Select the receipt text to copy it.");
    }
  }
  const stageNumber =
    phase === "arrival"
      ? "01"
      : phase === "atlas"
        ? "04"
        : phase === "result"
          ? "03"
          : "02";
  return (
    <div
      className={
        "experience phase-" +
        phase +
        (overlay ? " workspace-open" : "") +
        (navigating ? " is-travelling" : "")
      }
    >
      <a className="skip" href="#experience-content">
        Skip to content
      </a>
      <ErrorBoundary
        fallback={(retry) => (
          <div className="connection-error" role="status">
            The visual scene could not be displayed. Your case is still
            available.
            <button onClick={retry}>Retry the scene</button>
          </div>
        )}
      >
        <SignalScene
          phase={scenePhase}
          journeyKey={journey}
          activity={activity}
          activityStale={activityStale}
          onProgress={setSceneLoad}
          onTravelReady={(key) => {
            if (key === navigationRevision.current) {
              setChapterArrived(true);
              setNavigating(false);
            }
          }}
          teams={teams}
          issues={catalog.issues}
          draftSignal={draftSignal}
          resultNeedsReview={needsReview}
          resultKey={result?.record?.tracking_id}
          resultAlternatives={resultAlternatives}
          resultConfidence={result?.record?.confidence}
          activeIssueId={activeIssueId}
          selectedIssueId={selectedIssueId}
          onIssueHover={hoverIssue}
          onIssueSelect={selectIssue}
          workspaceOpen={Boolean((overlay && !workspaceClosing) || palette)}
          selectedTeam={
            scenePhase === "result" ? result?.record?.team_id : selectedTeam
          }
          onTeamSelect={(t) => {
            if (busyRef.current || navigationLock.current) return;
            setSelectedTeam(t.id);
            if (window.innerWidth <= 700)
              window.scrollTo({ top: 0, behavior: "instant" });
            tone();
          }}
          motion={motion && !palette}
        />
      </ErrorBoundary>
      <SceneLoader {...sceneLoad} />
      <LensCursor enabled={motion && !overlay && !palette} />
      <ObjectHandoff request={handoff} onComplete={() => setHandoff(null)} />
      <div className="screen-vignette" aria-hidden="true" />
      <header
        className={"experience-header" + (scrolled ? " is-scrolled" : "")}
      >
        <button
          className="wordmark"
          aria-label="ClariCase home"
          onClick={() => go("arrival")}
          disabled={interactionLocked}
        >
          <Mark />
          <span>
            ClariCase<small>FIND THE SIGNAL.</small>
          </span>
        </button>
        <div className="header-centre">
          <span className="status-dot" /> COMPLAINT INTELLIGENCE <span>/</span>{" "}
          VOL. 01
        </div>
        <button
          className="workspace-toggle"
          onPointerEnter={() => preloadOverview(version)}
          onFocus={() => preloadOverview(version)}
          onClick={() => openWorkspace()}
        >
          <span>Workspace</span>
          <span className="menu-glyph">
            <i />
            <i />
          </span>
        </button>
      </header>
      {connectionError && (
        <div className="connection-error" role="alert">
          Classification service unavailable. Your draft stays here.
          <button onClick={load}>
            Reconnect <ArrowUpRight size={14} />
          </button>
        </div>
      )}
      <main
        id="experience-content"
        className="experience-content"
        tabIndex={-1}
      >
        <div
          className={"chapter chapter-" + phase}
          key={phase}
          data-native-entry={nativeEntry}
          data-arrived={chapterArrived}
          data-instant={phase === "result" || phase === "processing"}
        >
          {phase === "arrival" && (
            <>
              <div className="arrival-copy">
                <div className="micro-label">
                  <span className="tiny-cross">+</span> EVERY STORY HAS A SIGNAL
                </div>
                <SplitTitle lines={["From noise.", <em>To clarity.</em>]} />
                <p className="arrival-description">
                  A thousand ways to describe a problem.
                  <br />
                  One place to find its direction.
                </p>
                <Magnetic
                  className="begin-button"
                  onClick={() => go("compose")}
                >
                  <span>Begin a case</span>
                  <span className="button-orb">
                    <ArrowUpRight size={25} />
                  </span>
                </Magnetic>
                <span className="begin-note">
                  Your words. A suggested issue. The right team.
                </span>
              </div>
              <div className="home-artwork-band" aria-hidden="true" />
              <div className="scene-caption">
                <span className="caption-rule" />
                <span>THE CLARITY ENGINE</span>
                <p>Complexity, taking shape.</p>
                <small>
                  <Grip size={13} /> Drag the sculpture to explore
                </small>
              </div>
              <button className="atlas-teaser" onClick={() => go("atlas")}>
                <span className="teaser-number">11</span>
                <span>
                  connected teams
                  <br />
                  <b>
                    Explore the atlas <ArrowUpRight size={12} />
                  </b>
                </span>
              </button>
            </>
          )}
          {phase === "compose" && (
            <div className="writing-stage">
              <button
                className="back-link"
                disabled={interactionLocked}
                onClick={() => go("arrival")}
              >
                <ArrowLeft size={15} /> Back to the field
              </button>
              <div className="micro-label">01 / THE STORY</div>
              <SplitTitle
                lines={["Start with", <em>what happened.</em>]}
                className="writing-title"
              />
              <form onSubmit={classify} className="narrative-form">
                <div className="narrative-label-row">
                  <label htmlFor="narrative">YOUR COMPLAINT</label>
                  <div
                    className="draft-signal"
                    aria-hidden="true"
                    style={{ "--draft-signal": draftSignal }}
                  >
                    <span>
                      {wordCount
                        ? "A STORY TAKING SHAPE"
                        : "A SPACE FOR YOUR WORDS"}
                    </span>
                    <div>
                      {Array.from({ length: 7 }, (_, i) => (
                        <i
                          key={i}
                          style={{
                            "--thread": i,
                            opacity:
                              0.2 +
                              Math.max(0, Math.min(1, draftSignal * 7 - i)) *
                                0.8,
                          }}
                        />
                      ))}
                    </div>
                  </div>
                </div>
                <textarea
                  id="narrative"
                  disabled={busy}
                  ref={compose}
                  value={text}
                  maxLength={20000}
                  onChange={(e) => {
                    setText(e.target.value);
                    setError("");
                  }}
                  placeholder="What went wrong? Tell us in your own words…"
                  onKeyDown={(e) => {
                    if ((e.metaKey || e.ctrlKey) && e.key === "Enter")
                      classify(e);
                  }}
                />
                <div className="narrative-meta">
                  <button
                    type="button"
                    disabled={busy}
                    aria-expanded={examplesOpen}
                    aria-controls="sample-stories"
                    onClick={() => setExamplesOpen(!examplesOpen)}
                  >
                    <Plus size={13} />{" "}
                    {examplesOpen ? "Close examples" : "Try a sample story"}
                  </button>
                  <span>{text.length.toLocaleString()} / 20,000</span>
                </div>
                {error && (
                  <p className="form-error" role="alert">
                    {error}
                  </p>
                )}
                <div className="submit-row">
                  <Magnetic
                    type="submit"
                    disabled={!health || interactionLocked}
                    className="submit-story"
                  >
                    <span>Find the signal</span>
                    <ArrowUpRight size={22} />
                  </Magnetic>
                  <small>⌘ / Ctrl + Enter</small>
                </div>
                <p className="privacy-note">
                  <ShieldCheck size={13} /> Leave out names and account numbers.
                  Detected identifiers are masked; some details may remain.
                </p>
                {examplesOpen && (
                  <div className="sample-stories" id="sample-stories">
                    <div className="sample-heading">A few ways to begin.</div>
                    {EXAMPLES.map((ex, i) => (
                      <button
                        type="button"
                        key={ex.name}
                        disabled={busy}
                        onClick={() => example(ex)}
                      >
                        <span>0{i + 1}</span>
                        <span>
                          {ex.name}
                          <small>{ex.category}</small>
                        </span>
                        <ArrowUpRight size={16} />
                      </button>
                    ))}
                    <small>
                      Synthetic examples. Nothing is submitted until you
                      classify.
                    </small>
                  </div>
                )}
              </form>
              <div className="writing-side-note" aria-hidden="true">
                <span className="tiny-cross">+</span>
                <span>
                  A story comes in.
                  <br />A direction comes out.
                </span>
              </div>
            </div>
          )}
          {phase === "processing" && (
            <div className="processing-copy" role="status" aria-live="polite">
              <div className="micro-label">
                <span className="status-dot" /> CLASSIFICATION IN PROGRESS
              </div>
              <SplitTitle lines={["Listening to", <em>your story.</em>]} />
              <p>
                Waiting for the model’s response.
                <br />
                Your draft is preserved.
              </p>
              <div className="waiting-wave" aria-hidden="true">
                {Array.from({ length: 28 }, (_, i) => (
                  <i key={i} style={{ "--i": i }} />
                ))}
              </div>
              <small>There’s a real complaint behind every signal.</small>
              <button className="back-link" onClick={cancelClassification}>
                <ArrowLeft size={15} /> Return to draft
              </button>
            </div>
          )}
          {phase === "result" && result && (
            <div className="result-stage">
              <div className="result-artwork-band" aria-hidden="true" />
              <div className="micro-label">
                <Check size={14} />{" "}
                {needsReview ? "SAVED FOR REVIEW" : "CLASSIFICATION COMPLETE"}
              </div>
              <SplitTitle
                lines={
                  needsReview
                    ? ["A closer look.", <em>A clearer answer.</em>]
                    : ["A direction,", <em>found.</em>]
                }
                className="result-title"
              />
              <div className="destination">
                <span className="destination-id">
                  <img
                    src={teamIcon(result.record.team_id)}
                    alt=""
                    decoding="async"
                  />
                  <b>{result.record.team_id}</b>
                </span>
                <div>
                  <small>
                    {result.record.status === "Assigned"
                      ? "REVIEWED DESTINATION"
                      : "SUGGESTED DESTINATION"}
                  </small>
                  <h2>
                    <DecodeText
                      text={shortName(result.record.team_id)}
                      motion={motion}
                    />
                  </h2>
                </div>
              </div>
              <div className="issue-answer">
                <span>THE ISSUE</span>
                <p className="issue-reveal">
                  {issue || "Awaiting specialist review"}
                </p>
              </div>
              <div className="result-measures">
                <div>
                  <strong>
                    {Math.round(result.record.confidence * 100)}
                    <em>%</em>
                  </strong>
                  <span>
                    {result.record.status === "Assigned"
                      ? "Original team confidence"
                      : "Team confidence"}
                  </span>
                </div>
                <div>
                  <span className="status-dot" />
                  <span>
                    {result.record.status === "Routed"
                      ? "Automatically classified"
                      : result.record.status}
                  </span>
                  <small>A suggestion, not confirmed external delivery.</small>
                </div>
              </div>
              <div className="receipt-line">
                <div>
                  <small>YOUR PRIVATE RECEIPT</small>
                  <code>
                    <DecodeText
                      text={result.record.tracking_id}
                      motion={motion}
                    />
                  </code>
                </div>
                <button
                  aria-label="Copy tracking receipt"
                  onClick={copyReceipt}
                >
                  <Copy size={17} />
                </button>
              </div>
              <div className="result-links">
                <button onClick={() => openWorkspace("decision")}>
                  Explore the decision <ArrowUpRight size={16} />
                </button>
                {needsReview && (
                  <button onClick={enterQueue}>
                    Follow into the review queue <ArrowUpRight size={16} />
                  </button>
                )}
                <button onClick={newCase}>
                  Another story <Plus size={16} />
                </button>
              </div>
              <button
                className="result-atlas-link"
                onClick={() => go("atlas", false, result.record.team_id)}
              >
                <Orbit size={15} /> Find this team in the atlas{" "}
                <ArrowUpRight size={14} />
              </button>
            </div>
          )}
          {phase === "atlas" && (
            <>
              <div className="atlas-heading">
                <div className="micro-label">04 / THE CONNECTED FIELD</div>
                <SplitTitle
                  lines={["Every story.", <em>A place to go.</em>]}
                  className="atlas-title"
                />
                <p>Choose a destination to explore its issues.</p>
                <p className="atlas-data-legend" role="status">
                  <span className="atlas-legend-measure" aria-hidden="true">
                    Last available snapshot · newest 50,000 records. Size and
                    glow show volume; amber sparks show review workload.
                    <small>
                      Sparks are grouped, not one per case. Updated 12:59 PM.
                    </small>
                  </span>
                  <span className="atlas-legend-compact">
                    {activity
                      ? `${activityStale ? "Saved" : "Live"} case counts · amber sparks mark review work.`
                      : activityStale
                        ? "Activity unavailable. Teams remain available."
                        : "Loading case activity…"}
                  </span>
                  <span className="atlas-legend-content">
                    {activity
                      ? `${activityStale ? "Last available snapshot" : "Live case snapshot"} · newest 50,000 records. Size and glow show volume; amber sparks show review workload.`
                      : activityStale
                        ? "Activity unavailable. All team destinations remain available."
                        : "Loading case activity…"}
                    {activity && (
                      <small>
                        Sparks are grouped, not one per case. Updated{" "}
                        {new Date(activity.updated_at).toLocaleTimeString([], {
                          hour: "2-digit",
                          minute: "2-digit",
                        })}
                        .
                      </small>
                    )}
                  </span>
                </p>
              </div>
              <div className="atlas-info">
                <span>11</span>
                <p>
                  PRODUCT TEAMS
                  <br />
                  ONE CONNECTED SYSTEM
                </p>
              </div>
              {!selected && (
                <button
                  className="atlas-list-button"
                  onClick={() => openWorkspace("teams")}
                >
                  Open team directory <ArrowUpRight size={14} />
                </button>
              )}
              {selected && (
                <aside className="atlas-detail" key={selected.id}>
                  <button
                    className="atlas-detail-close"
                    aria-label="Close team details"
                    onClick={closeTeam}
                  >
                    <X size={17} />
                  </button>
                  <button className="atlas-detail-back" onClick={closeTeam}>
                    <ArrowLeft size={13} /> All destinations
                  </button>
                  <div className="micro-label">
                    DESTINATION {selected.id.slice(1)}
                  </div>
                  <h2 tabIndex={-1}>{shortName(selected.id)}</h2>
                  <p>{selected.name}</p>
                  <span className="atlas-issue-count">
                    {
                      catalog.issues.filter((i) => i.team_id === selected.id)
                        .length
                    }{" "}
                    issue categories
                  </span>
                  {selectedIssue && (
                    <div
                      className="atlas-selected-issue"
                      role="status"
                      aria-live="polite"
                    >
                      <small>EXPLORING THIS ISSUE</small>
                      <p>{selectedIssue.label.split(" :: ").pop()}</p>
                    </div>
                  )}
                  <div className="atlas-issues">
                    {catalog.issues
                      .filter((i) => i.team_id === selected.id)
                      .map((i) => (
                        <button
                          type="button"
                          key={i.id}
                          className={
                            (activeIssueId === i.id ? "is-active " : "") +
                            (selectedIssueId === i.id ? "is-selected" : "")
                          }
                          aria-pressed={selectedIssueId === i.id}
                          data-issue-id={i.id}
                          onPointerEnter={() => hoverIssue(i.id)}
                          onPointerLeave={(e) => {
                            if (document.activeElement !== e.currentTarget)
                              hoverIssue(null);
                          }}
                          onFocus={() => hoverIssue(i.id)}
                          onBlur={() => hoverIssue(null)}
                          onClick={() => selectIssue(i.id)}
                        >
                          <span>↗</span>
                          {i.label.split(" :: ").pop()}
                        </button>
                      ))}
                  </div>
                  <button className="atlas-start" onClick={() => go("compose")}>
                    Start with a complaint <ArrowUpRight size={16} />
                  </button>
                </aside>
              )}
            </>
          )}
        </div>
      </main>
      <div className="coordinate-label" aria-hidden="true">
        CC / {stageNumber}
        <span>STORY / ISSUE / TEAM</span>
      </div>
      <nav className="scene-dock" aria-label="Experience navigation">
        <button
          className={phase === "arrival" ? "current" : ""}
          disabled={interactionLocked}
          aria-current={phase === "arrival" ? "page" : undefined}
          onClick={() => go("arrival")}
        >
          <span>01</span> The field
        </button>
        <span className="dock-divider" />
        <button
          className={
            ["compose", "processing", "result"].includes(phase) ? "current" : ""
          }
          disabled={interactionLocked}
          aria-current={
            ["compose", "processing", "result"].includes(phase)
              ? "page"
              : undefined
          }
          onClick={() => go(result ? "result" : "compose")}
        >
          <span>02</span> {result ? "Your case" : "Your story"}
        </button>
        <span className="dock-divider" />
        <button
          className={phase === "atlas" ? "current" : ""}
          disabled={interactionLocked}
          aria-current={phase === "atlas" ? "page" : undefined}
          onClick={() => go("atlas")}
        >
          <span>03</span> The atlas
        </button>
      </nav>
      <footer className="experience-footer">
        <div className="system-state">
          <span className={"status-dot " + (health ? "" : "disconnected")} />
          <span>
            {health
              ? health.mode === "demo"
                ? "DEMO WORKSPACE"
                : "LOCAL WORKSPACE"
              : "CONNECTING"}
            <small>
              {health?.pipeline || "Checking classification service"}
            </small>
          </span>
        </div>
        <div className="sensory-controls">
          <button
            aria-label={motion ? "Pause animation" : "Enable animation"}
            aria-pressed={!motion}
            onClick={() => setMotion(!motion)}
          >
            {motion ? <Pause size={13} /> : <Play size={13} />}
            <span>Motion {motion ? "on" : "off"}</span>
          </button>
          <button
            aria-label={sound ? "Mute sound" : "Enable sound"}
            aria-pressed={sound}
            onClick={toggleSound}
          >
            {sound ? <Volume2 size={14} /> : <VolumeX size={14} />}
            <span>Sound {sound ? "on" : "off"}</span>
          </button>
          {sound && (
            <label className="sound-volume">
              <span className="sr-only">Sound volume</span>
              <input
                aria-label="Sound volume"
                type="range"
                min="0"
                max="0.7"
                step="0.01"
                value={volume}
                onChange={(e) => {
                  const v = Number(e.target.value);
                  setVolume(v);
                  audio.current?.volume(v);
                }}
              />
            </label>
          )}
        </div>
      </footer>
      {overlay && (
        <WorkspaceShell
          page={overlay}
          pages={PAGES}
          onNavigate={setOverlay}
          onExitStart={() => setWorkspaceClosing(true)}
          onClose={() => {
            setOverlay(null);
            setWorkspaceClosing(false);
          }}
          version={version}
          catalog={catalog}
          connected={Boolean(health)}
          motion={motion}
          onMotion={() => setMotion((value) => !value)}
        >
          {overlay === "queue" && (
            <Queue
              catalog={catalog}
              notify={notify}
              version={version}
              initialReceipt={queueReceipt}
              onChange={() => {
                setVersion((v) => v + 1);
                setResult(null);
                if (phase === "result") go("compose");
              }}
            />
          )}
          {overlay === "batch" && (
            <Batch notify={notify} onChange={() => setVersion((v) => v + 1)} />
          )}
          {overlay === "activity" && <Analytics version={version} />}
          {overlay === "track" && <Track />}
          {overlay === "teams" && (
            <Teams
              teams={teams}
              catalog={catalog}
              onTeam={(t) => {
                if (busyRef.current) return;
                setOverlay(null);
                go("atlas", false, t.id);
              }}
            />
          )}
          {overlay === "decision" && result && (
            <ResultCard
              defaultExpanded
              result={result}
              notify={notify}
              onReview={enterQueue}
              onUpdate={(data) => {
                setResult((previous) =>
                  previous?.record.tracking_id === data.record.tracking_id
                    ? data
                    : previous,
                );
                setVersion((value) => value + 1);
              }}
            />
          )}
        </WorkspaceShell>
      )}
      {palette && (
        <Modal
          title="Where to?"
          variant="command"
          onClose={() => setPalette(false)}
        >
          <div className="command-search">
            <Search size={18} />
            <input
              autoFocus
              aria-label="Search workspace"
              placeholder="Search workspace…"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
          </div>
          <div className="command-items">
            {PAGES.filter((p) =>
              p[1].toLowerCase().includes(query.toLowerCase()),
            ).map(([id, name, , Icon]) => (
              <button key={id} onClick={() => openWorkspace(id)}>
                <Icon size={20} />
                {name}
                <ArrowUpRight size={18} />
              </button>
            ))}
          </div>
        </Modal>
      )}
      {toast &&
        createPortal(
          <div className="toast" role="status">
            <Check size={17} />
            {toast}
            <button
              aria-label="Dismiss notification"
              onClick={() => setToast("")}
            >
              <X size={14} />
            </button>
          </div>,
          document.body,
        )}
    </div>
  );
}
createRoot(document.getElementById("root")).render(
  <ErrorBoundary>
    <App />
  </ErrorBoundary>,
);
