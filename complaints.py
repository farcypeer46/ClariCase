"""ClariCase complaint routing console.

Three tabs: route a single complaint, route a CSV of complaints in bulk, and
track a complaint by its tracking ID.

Served as the home page by streamlit_app.py (run: streamlit run streamlit_app.py).
"""

import html
import hashlib
import os
import time
import uuid
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from src.app import bulk, theme
from src.app.jobs import BatchRunner, summary as batch_summary
from src.app.bulk import issue_name
from src.app.highlight import highlight
from src.app.pii import DATE_REDACTION, REDACTION, mask
from src.app.storage import build_record, make_store, normalise_tracking_id
from src.improved_model_1.predict import load_model
from src.app.inference import predict, pipeline_name, MAX_TEXT_CHARS
from src.app.security import track_limits
from src.app.settings import production
from src.obs import logsetup

MIN_WORDS = bulk.MIN_WORDS

# How many teams to show, by the top team's confidence:
# above 80% -> 1, 50-80% -> top 2, below 50% -> top 3. Issues always show
# the top ISSUES_SHOWN.
SINGLE_ABOVE = 0.80
PAIR_FROM = 0.50
ISSUES_SHOWN = 3

# Prediction takes well under a second once the model is loaded; each step
# stays on screen this long so the progress is readable.
STEP_PAUSE_SEC = 0
# How long the fully ticked checklist stays before the result appears.
DONE_PAUSE_SEC = 0

# Bulk rows are saved in chunks; each chunk is saved whole or not at all.
SAVE_CHUNK = 500
PHRASES_SHOWN = 5

st.set_page_config(page_title="ClariCase", page_icon=":material/forum:",
                   layout="wide")

# Initialise the shared pipeline logging exactly once per process, right after
# the page config (Req 1.1). ``configure`` is idempotent, so Streamlit reruns
# that re-execute this module never add duplicate handlers (Req 1.2), and it is
# written never to raise (Req 9.1), so a logging-setup fault cannot stop the
# app from loading.
logsetup.configure()

# Child of the shared ``claricase`` logger (Req 1.4). Defined before any
# resource helper runs (``get_store`` is called at import below) so those
# helpers and the existing ``log.exception`` / ``log.warning`` calls in this
# module all land in the same shared log files. Routing through ``logsetup`` is
# additive: it changes where the lines go, not whether they are emitted.
log = logsetup.get_logger(__name__)

# The dark band reaches this far down; cards start on it and overlap it.
st.markdown(theme.css(band_px=330), unsafe_allow_html=True)


# ---------------------------------------------------------------- resources
@st.cache_resource
def get_model():
    # @st.cache_resource means this body runs only on a cache miss, so a log
    # line here records an actual model load, not a cache hit (Req 3.3). The
    # load is timed and logged additively; logging is guarded so a logging fault
    # can never stop the model from loading (Req 9.1). ``load_model`` logs its
    # own load too, but this line marks the load as happening here, in the app,
    # on a cache miss.
    start = time.perf_counter()
    model = load_model()
    duration_ms = int(round((time.perf_counter() - start) * 1000))
    try:
        log.info("model loaded (cache miss)",
                 extra={"step": "get_model", "duration_ms": duration_ms})
    except Exception:
        pass
    return model


@st.cache_resource
def get_store():
    store = make_store(st.secrets)
    # Record which store was resolved and whether it persists across restarts
    # (Req 3.5). ``make_store`` already logs presence of the Supabase secrets
    # without their values (Property 3); this line names the chosen store type.
    # Guarded so a logging fault cannot change which store is returned (Req 9.1).
    try:
        log.info(
            "store resolved",
            extra={"step": "get_store",
                    "store": type(store).__name__,
                    "persistent": bool(getattr(store, "persistent", False))},
        )
    except Exception:
        pass
    return store


store = get_store()

EXPLAIN_CACHE_DB = (Path(__file__).resolve().parent / "data" / "cache"
                    / "explain" / "llm_cache.sqlite")
AGENT_DRIVERS_SHOWN = 10


def _secrets():
    try:
        return st.secrets
    except Exception:
        return None


@st.cache_resource
def get_explainer():
    from src.agentic.llm import PromptCache
    from src.explain.cache import ExplanationCache
    from src.explain.config import load_config
    from src.explain.narrator import Narrator
    cfg = load_config(os.environ, _secrets())
    # Log the narrator's resolved state: whether it is enabled, its backend and
    # model (Req 3.6). On invalid config, log the reasons so a disabled narrator
    # is diagnosable. ``cfg.invalid`` holds (setting, reason) pairs whose reasons
    # never contain a value, and the API key is never logged (Req 6.3,
    # Property 3). All guarded so a logging fault cannot stop the explainer being
    # built (Req 9.1).
    try:
        log.info(
            "explainer resolved",
            extra={"step": "get_explainer",
                   "enabled": cfg.enabled,
                   "backend": cfg.backend,
                   "model": cfg.model},
        )
        if cfg.invalid:
            log.warning(
                "narrator config invalid",
                extra={"step": "get_explainer",
                       "invalid": [{"setting": setting, "reason": reason}
                                   for setting, reason in cfg.invalid]},
            )
    except Exception:
        pass
    return Narrator(cfg, prompt_cache=PromptCache(EXPLAIN_CACHE_DB),
                    explanation_cache=ExplanationCache())


def agent_view_enabled() -> bool:
    if not st.session_state.get("admin_ok") or time.time() >= st.session_state.get("admin_expires", 0):
        return False
    raw = os.environ.get("CLARICASE_AGENT_VIEW")
    if not raw:
        try:
            raw = st.secrets.get("CLARICASE_AGENT_VIEW")
        except Exception:
            raw = None
    return str(raw or "false").strip().lower() in ("1", "true", "yes", "on")


# ---------------------------------------------------------------- helpers
esc = html.escape


def candidates_to_show(candidates: list[dict]) -> list[dict]:
    top = candidates[0]["confidence"]
    n = 1 if top > SINGLE_ABOVE else 2 if top >= PAIR_FROM else 3
    return candidates[:n]


def status_mark(status: str) -> str:
    css, text = {"Routed": ("cc-s-ok", "Automatically classified"),
                 "Under review": ("cc-s-warn", "Needs review"),
                 "Assigned": ("cc-s-ok", "Assigned")}.get(
        status, ("", status))
    return f'<span class="cc-status {css}">{esc(text)}</span>'


def panel_title(title: str, note: str = "") -> str:
    note_html = f"<span>{note}</span>" if note else ""
    return f'<div class="cc-ph">{title}{note_html}</div>'


def html_block(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def bar_rows(items: list[tuple[str, float]]) -> str:
    rows = []
    for i, (name, conf) in enumerate(items):
        pct = round(min(max(conf, 0.0), 1.0) * 100)
        rows.append(
            f'<div class="cc-bar-row{" top" if i == 0 else ""}"><span '
            f'class="cc-bar-name">{esc(name)}</span><div class="cc-track">'
            f'<div class="cc-fill" style="width:{pct}%"></div></div>'
            f'<span class="cc-bar-val">{pct}%</span></div>')
    return "".join(rows)


def intro(title: str, sub: str) -> None:
    html_block(f'<h2 class="cc-h1">{title}</h2><div class="cc-sub">{sub}</div>')


# ---------------------------------------------------------------- single
def handle_submit() -> None:
    # Only captures the text; the work runs in process_complaint() so the
    # page can show progress steps while it happens.
    text = st.session_state["complaint_text"].strip()
    if len(text.split()) < MIN_WORDS or len(text) > MAX_TEXT_CHARS:
        # Log that intake was skipped for being too short, recording the word
        # count only, never the raw complaint text (Req 3.1, 6.1). Guarded so a
        # logging fault cannot change the control flow (Req 9.1).
        try:
            log.info("intake skipped: too short",
                     extra={"step": "intake",
                            "word_count": len(text.split()),
                            "min_words": MIN_WORDS})
        except Exception:
            pass
        st.session_state["submit_result"] = {"kind": "too_short"}
        return
    st.session_state["submit_result"] = None
    # Redact before anything downstream sees it: the raw text is never
    # forwarded unnecessarily. Masking is best-effort. Length is checked first so a
    # complaint is not rejected for the words masking removes.
    st.session_state["pending_text"] = mask(text)
    if st.session_state.get("last_submission_text") != mask(text):
        st.session_state["submission_id"] = "CC-" + uuid.uuid4().hex.upper()
        st.session_state["last_submission_text"] = mask(text)


STEPS = ("Masking detected identifiers", "Identifying the team",
         "Assigning the issue", "Saving and assigning a tracking ID")


def render_steps(placeholder, current: int) -> None:
    # Steps before `current` are done, `current` is in progress, rest pending.
    items = []
    for i, name in enumerate(STEPS):
        state = "done" if i < current else "now" if i == current else "todo"
        items.append(f'<li class="{state}">{name}</li>')
    # A fresh key per step: each redraw is a new element in the same run.
    with placeholder.container(key=f"card_steps_{current}"):
        html_block(panel_title("Processing")
                   + f'<ul class="cc-proc">{"".join(items)}</ul>')


def process_complaint(text: str) -> dict:
    # Set a correlation id at the very top so every downstream log line in this
    # complaint's pipeline shares one id and can be filtered as a single trace
    # (Req 4.1, Property 4). No tracking id exists yet here (build_record mints
    # it later), so call with no argument to generate a stable ``req-`` id.
    # Guarded so a logging fault can never alter the flow (Req 9.1).
    try:
        logsetup.new_correlation_id()
    except Exception:
        pass

    # Log intake with a masked snippet and the redaction count only; ``text`` is
    # already masked upstream, and only a count (never the matched values or raw
    # text) is recorded (Req 3.1, 3.2, 6.1, Property 2/3). Guarded (Req 9.1).
    try:
        redactions = text.count(REDACTION) + text.count(DATE_REDACTION)
        log.info("intake received",
                 extra={"step": "intake",
                        "characters": len(text),
                        "redactions": redactions})
    except Exception:
        pass

    try:
        if store.get(st.session_state["submission_id"]):
            return {"kind": "already_saved", "id": st.session_state["submission_id"]}
    except Exception:
        return {"kind": "error", "message": "Storage is unavailable. Your draft is retained; please retry."}
    placeholder = st.empty()
    render_steps(placeholder, 0)
    time.sleep(STEP_PAUSE_SEC)

    # One model call gives both; the steps show the team, then the issue.
    render_steps(placeholder, 1)
    try:
        prediction = predict(text, model=None if os.getenv("CLARICASE_PRODUCT_URL") else get_model())
    except Exception as exc:
        log.error("prediction failed", extra={"exc_type": type(exc).__name__})
        placeholder.empty()
        return {"kind": "error", "message": "Classification is unavailable. Your draft is retained; please retry."}
    time.sleep(STEP_PAUSE_SEC)

    render_steps(placeholder, 2)
    time.sleep(STEP_PAUSE_SEC)

    render_steps(placeholder, 3)
    with logsetup.log_step(log, "build_record"):
        record = build_record(text, prediction)
        record["tracking_id"] = st.session_state["submission_id"]
    try:
        with logsetup.log_step(log, "store_save"):
            store.add(record)
    except Exception:
        # Log the store failure (step, correlation id, exception type/message
        # via exc_info) and the store type before the existing error return
        # (Req 3.5, 7.1, 7.2, 7.3). Existing error handling is unchanged: the
        # pipeline still returns ``{"kind": "error"}``. Guarded so a logging
        # fault cannot mask the original failure (Req 9.1).
        try:
            log.error("store save failed",
                      exc_info=True,
                      extra={"step": "store_save",
                             "store": type(store).__name__})
        except Exception:
            pass
        placeholder.empty()
        return {"kind": "error"}
    time.sleep(STEP_PAUSE_SEC)

    render_steps(placeholder, len(STEPS))
    time.sleep(DONE_PAUSE_SEC)
    placeholder.empty()
    return {"kind": "sent", "record": record, "prediction": prediction}


def render_result(record: dict, prediction: dict) -> None:
    teams = candidates_to_show(prediction["top_k"])
    issues = prediction["issue_top_k"][:ISSUES_SHOWN]
    routed = prediction["route"] == "auto"
    top = teams[0]

    also = ""
    if len(teams) > 1:
        others = ", ".join(f'{esc(t["team_name"])} ({round(t["confidence"] * 100)}%)'
                           for t in teams[1:])
        also = f'<div class="cc-also">Also possible: {others}</div>'
    note = ("" if routed else
            '<div class="cc-also">Specialist review is required before this decision is confirmed.</div>')
    html_block(
        f'<div class="cc-result-top"><div class="cc-team">'
        f'<div class="cc-avatar">{theme.team_code(top.get("team_id"), top["team_name"])}</div>'
        f'<div><div class="cc-team-label">{"Suggested team" if routed else "Most likely team"}</div>'
        f'<div class="cc-team-name">{esc(top["team_name"])}</div>'
        f'<div class="cc-meta">{status_mark(record["status"])}</div>'
        f'</div></div>'
        f'{theme.gauge(top["confidence"], theme.ACCENT if routed else theme.WARN)}'
        f'</div>{also}{note}'
        '<div class="cc-label">Tracking ID</div>')
    st.code(record["tracking_id"], language=None)
    html_block(
        '<div class="cc-muted cc-track-note">Copy this ID to check progress on '
        'the Track tab.</div>'
        f'<div class="cc-label">{"Likely issue" if len(issues) == 1 else "Likely issues"}</div>'
        + bar_rows([(issue_name(i["issue_label"]), i["confidence"]) for i in issues if i.get("confidence") is not None]))
    for issue in issues:
        if issue.get("confidence") is None:
            st.write(issue_name(issue["issue_label"]))
    if not issues:
        st.info("Issue unresolved — specialist review required.")
    st.caption("Keep your tracking ID private. It provides access to status. No external team delivery has been confirmed.")


def _explain(record: dict, prediction: dict) -> dict:
    # Returns {"explanation", "record", "audit"}; explanation is None when
    # nothing could be produced. Never raises.
    from src.explain.labels import display_label
    from src.explain.pipeline import explain_streamlit
    bundle = get_model()
    text = record["complaint_text"]          # already masked
    issues = prediction["issue_top_k"][:3]
    outcome = {
        "chosen_team": {"id": prediction["predicted_team_id"],
                        "name": prediction["predicted_team_name"]},
        "top_issues": [{"rank": n, "issue_id": i["issue_id"],
                        "label": i["issue_label"],
                        "display_label": display_label(i["issue_label"]),
                        "prob": i["confidence"]}
                       for n, i in enumerate(issues, 1)],
        "issue_order": "probability",
        "auto_route": prediction["route"] == "auto",
        "route": prediction["route"],
        "scenario": "primary_only",
    }
    try:
        # Time the explain stage as step ``explain`` (Req 3.6, 7.1). ``log_step``
        # re-raises on error; the existing ``except`` below still catches it and
        # keeps ``_explain`` non-raising. Logging is additive only, so a logging
        # fault cannot change which branch runs or what is returned (Req 9.2).
        with logsetup.log_step(log, "explain", scenario=outcome["scenario"],
                               route=outcome["route"]):
            result = explain_streamlit(
                request_id=str(uuid.uuid4()), raw_text=text, masked_text=text,
                vectorizer=bundle["vectorizer"], hsvm=bundle["model"],
                team_classes=bundle["team_classes"],
                served_issues=[i["issue_id"] for i in issues],
                confidence=prediction["confidence"],
                global_threshold=bundle.get("global_threshold"),
                outcome=outcome,
                model_versions={"improved_model_1": prediction["model_name"]},
                narrator=get_explainer(),
                # Lets the privacy check confirm each cited n-gram is derivable
                # from the masked text with the model's own vectorizer; without
                # it a cruder fallback rejects valid drivers.
                vectorizers={"improved_model_1": bundle["vectorizer"]})
    except Exception:
        log.exception("explanation failed")
        return {"explanation": None, "record": None, "audit": []}
    if result.error or result.narration is None:
        log.warning("explanation unavailable: %s", result.error)
        # Record that no explanation was produced and why (Req 3.6). Guarded so
        # a logging fault can never alter the return value (Req 9.1).
        try:
            log.info("explanation not produced",
                     extra={"step": "explain", "produced": False,
                            "reason": result.error or "no narration"})
        except Exception:
            pass
        return {"explanation": None, "record": result.record, "audit": []}
    # Record that an explanation was produced (Req 3.6); guarded (Req 9.1).
    try:
        log.info("explanation produced",
                 extra={"step": "explain", "produced": True})
    except Exception:
        pass
    return {"explanation": result.narration.explanation,
            "record": result.record, "audit": result.narration.audit}


def _phrases(decision_record) -> list[str]:
    # Positive text drivers of the chosen team, already checked by the
    # privacy guard to come from the masked text.
    try:
        sec = decision_record.sections["improved_model_1"]
    except (AttributeError, KeyError, TypeError):
        return []
    out = []
    for d in sec.drivers or []:
        # The phrase is the driver's label: the vectorizer feature name,
        # "word__<n-gram>" or "char__<fragment>". Only whole words are shown.
        label = d.text or d.label or ""
        if label.startswith("char__"):
            continue
        phrase = label.removeprefix("word__")
        if d.kind == "ngram" and phrase and d.contribution > 0 \
                and phrase not in out:
            out.append(phrase)
        if len(out) == PHRASES_SHOWN:
            break
    return out


def render_why_panel(record: dict, prediction: dict) -> None:
    if prediction.get("issue_result") is not None:
        decision = prediction["issue_result"]
        st.write("Issue review: " + decision.get("status", "unresolved").replace("_", " "))
        st.write(decision.get("reason", "Specialist review required."))
        for quote in decision.get("evidence", []):
            st.text(quote)
        st.caption("This is a proposed issue, not a calibrated confidence estimate.")
        return
    if os.getenv("CLARICASE_PRODUCT_URL"):
        st.caption("Prediction supplied by the product service; no local-model explanation is substituted.")
        return
    if not st.checkbox("Show model explanation", key="explain_" + record["tracking_id"]):
        return
    key = record["tracking_id"]
    cache = st.session_state.setdefault("explanations", {})
    with st.container():
        if key not in cache:
            html_block('<div class="cc-label">Why this team</div>')
            with st.spinner("Explaining this decision…"):
                cache[key] = _explain(record, prediction)
            entry = cache[key]
            if entry["explanation"] is not None and entry["record"] is not None:
                try:
                    store.update(key, {
                        "decision_record": entry["record"].model_dump(mode="json"),
                        "explanation": entry["explanation"].model_dump(mode="json"),
                        "explanation_audit": [a.model_dump(mode="json")
                                              for a in entry["audit"]]})
                except Exception:
                    log.exception("could not store explanation")
                    entry["not_saved"] = True
            st.rerun()

        entry = cache[key]
        expl = entry["explanation"]
        if expl is None:
            html_block('<div class="cc-label">Why this team</div><div '
                       'class="cc-muted">No explanation is available for '
                       'this decision.</div>')
            return

        source = ("AI-written" if expl.source == "llm" else "Standard wording")
        phrases = _phrases(entry["record"])
        parts = ['<div class="cc-why"><div class="cc-label">Why this team</div>'
                 f'<p>{esc(expl.consumer_summary)}</p>']
        if phrases:
            parts.append('<div class="cc-label">Phrases that drove the '
                         'decision</div><div class="cc-excerpt">'
                         + highlight(record["complaint_text"], phrases)
                         + '</div>')
        parts.append(f'<div class="cc-src">{theme.ICON_CHECK}{source} · every '
                     f'statement checked against the decision record</div></div>')
        html_block("".join(parts))
        if entry.get("not_saved"):
            st.caption("Explanation not saved.")

        if agent_view_enabled():
            st.markdown("**Agent summary**")
            st.write(expl.agent_summary)
            sec = entry["record"].sections["improved_model_1"]
            drivers = sec.drivers[:AGENT_DRIVERS_SHOWN]
            # Show the phrases that pushed the routing toward (or away from)
            # the chosen team as readable words, not raw feature labels. The
            # vectorizer prefixes (word__/char__) are stripped, char n-grams
            # are hidden, and the signed weight becomes a plain direction.
            phrases = []
            for d in drivers:
                label = (d.text or d.label or "")
                if label.startswith("char__"):
                    continue
                phrase = label.removeprefix("word__").strip()
                if not phrase:
                    continue
                direction = "supports" if d.contribution >= 0 else "counts against"
                phrases.append((phrase, direction))
            if phrases:
                st.markdown("**What influenced this routing**")
                supports = [p for p, dirn in phrases if dirn == "supports"]
                against = [p for p, dirn in phrases if dirn == "counts against"]
                if supports:
                    st.markdown("Supports this team: " + ", ".join(f"*{p}*" for p in supports))
                if against:
                    st.markdown("Counts against: " + ", ".join(f"*{p}*" for p in against))


def empty_preview() -> str:
    """Explain the result without presenting invented predictions."""
    return ('<div class="cc-preview"><div class="cc-section-kicker">Classification preview</div>'
            '<div class="cc-empty-icon" aria-hidden="true">◎</div><h3>From story to structure.</h3>'
            '<p>Your result will appear here after you submit a complaint. You stay in control of the next step.</p>'
            '<div class="cc-preview-row"><span class="cc-preview-num">01</span><div><b>Suggested team</b><small>The relevant financial product team</small></div><span>↗</span></div>'
            '<div class="cc-preview-row"><span class="cc-preview-num">02</span><div><b>Issue &amp; supporting context</b><small>Understand the classification</small></div><span>≡</span></div>'
            '<div class="cc-preview-row"><span class="cc-preview-num">03</span><div><b>A private tracking receipt</b><small>Follow the review status later</small></div><span>⌁</span></div></div>')


def render_single_tab() -> None:
    intro("Start with the customer’s story",
          "Describe the complaint without names or sensitive identifiers. "
          "ClariCase suggests a team and issue for review.")
    left, right = st.columns([1, 1.05], gap="medium")

    with left:
        with st.container(key="card_composer"):
            html_block(panel_title("New complaint", "01 / INTAKE"))
            with st.form("complaint", border=False):
                st.text_area(
                    "What happened?", key="complaint_text", height=230, max_chars=MAX_TEXT_CHARS,
                    label_visibility="collapsed",
                    placeholder="For example: I was charged an overdraft fee "
                                "even though I had enough money in my account. "
                                "I'd like the fee refunded.")
                note, btn = st.columns([1.4, 1], vertical_alignment="center")
                with note:
                    html_block(f'<div class="cc-note">{theme.ICON_LOCK}<span>'
                               f'Detected identifiers become <span class="cc-x">'
                               f'XXXX</span>; masking may miss details</span></div>')
                with btn:
                    st.form_submit_button("Route", type="primary",
                                          icon=":material/arrow_forward:",
                                          on_click=handle_submit,
                                          width="stretch")

    with right:
        pending = st.session_state.pop("pending_text", None)
        if pending:
            st.session_state["submit_result"] = process_complaint(pending)

        result = st.session_state.get("submit_result")
        if result is None:
            with st.container(key="card_empty"):
                html_block(empty_preview())
        elif result["kind"] == "too_short":
            with st.container(key="card_short"):
                st.warning(f"Please describe the complaint in at least "
                           f"{MIN_WORDS} words and at most {MAX_TEXT_CHARS:,} characters.")
        elif result["kind"] == "error":
            with st.container(key="card_error"):
                st.error(result.get("message", "We couldn't save this complaint. Your draft is retained; please retry."))
        elif result["kind"] == "already_saved":
            st.success("This submission is already saved. Use Track to see the latest reviewed decision.")
            st.code(result["id"], language=None)
        else:
            with st.container(key="card_result"):
                render_result(result["record"], result["prediction"])
                render_why_panel(result["record"], result["prediction"])


# ---------------------------------------------------------------- bulk
def stepper(current: int) -> str:
    names = ("Upload", "Map columns", "Review results", "Export")
    items = []
    for i, name in enumerate(names, 1):
        state = "done" if i < current else "now" if i == current else ""
        current_attr = ' aria-current="step"' if i == current else ""
        items.append(f'<li class="{state}"{current_attr}>{i}. {name}</li>')
    return f'<ol class="cc-crumbs" aria-label="Progress">{"".join(items)}</ol>'


@st.cache_resource
def get_batch_runner():
    directory = os.getenv("CLARICASE_JOB_DIR")
    if production() and not directory:
        raise RuntimeError("Production bulk uploads require a persistent CLARICASE_JOB_DIR")
    return BatchRunner(directory or Path(__file__).resolve().parent / "data/app/batches")


@st.fragment(run_every="2s")
def render_batch(job_id):
    runner = get_batch_runner()
    state = runner.read(job_id)
    st.progress(state["completed"] / state["total"],
                text=f"{state['state'].capitalize()}: {state['completed']} of {state['total']} rows")
    st.caption("Private batch receipt — save this to resume after a restart:")
    st.code(job_id, language=None)
    run = batch_summary(state)
    render_bulk_summary(run)
    render_bulk_results(run)
    incomplete = state["state"] != "complete" or any(r["status"] in ("Failed", "Not saved") for r in run["results"])
    if incomplete and st.button("Resume / retry unfinished rows", key="retry_" + job_id):
        runner.start(job_id, [], None, predict, store)
        st.rerun(scope="fragment")


def render_bulk_summary(run: dict) -> None:
    results = run["results"]
    s = bulk.summarise(results)
    auto_pct = f"{s['auto'] / s['routed']:.0%} of routed" if s["routed"] else "—"
    with st.container(key="card_summary"):
        html_block(
            panel_title("Batch summary", f"{len(results):,} of {run['total']:,} row outcomes available")
            + '<div class="cc-stats" style="margin-top:14px">'
            + theme.stat("Routed", f"{s['routed']:,}", f"of {run['total']:,} rows")
            + theme.stat("Automatically classified", f"{s['auto']:,}", auto_pct)
            + theme.stat("Needs review", f"{s['review']:,}", "for a specialist")
            + theme.stat("Failed / unsaved", f"{s['failed']:,}", "see row outcomes")
            + '</div>')
        if s["teams"]:
            top = s["teams"][0][1]
            rows = []
            for name, n in s["teams"][:6]:
                w = round(n / top * 100)
                rows.append(
                    f'<div class="cc-bar-row" style="grid-template-columns:'
                    f'minmax(0,240px) minmax(0,1fr) 48px"><span '
                    f'class="cc-bar-name">{esc(name)}</span><div '
                    f'class="cc-track"><div class="cc-fill" style="width:{w}%">'
                    f'</div></div><span class="cc-bar-val">{n:,}</span></div>')
            rest = sum(n for _, n in s["teams"][6:])
            if rest:
                rows.append(f'<div class="cc-muted">Other teams: {rest:,}</div>')
            html_block('<div class="cc-label">By team</div>' + "".join(rows))


def render_bulk_results(run: dict) -> None:
    results = run["results"]
    s = bulk.summarise(results)
    with st.container(key="card_results"):
        head, actions = st.columns([1, 1], vertical_alignment="center")
        with head:
            html_block('<div class="cc-ph" style="border:0;padding:0">Results'
                       '</div>')
        with actions:
            st.download_button("Export CSV", bulk.export_csv(results),
                               file_name="claricase_routed.csv",
                               mime="text/csv", type="primary",
                               width="stretch")
        f_col, q_col = st.columns([1.2, 1], vertical_alignment="bottom")
        with f_col:
            options = {f"All {len(results):,}": "all",
                       f"Auto-routed {s['auto']:,}": "Routed",
                       f"Needs review {s['review']:,}": "Under review", "Failed": "Failed", "Not saved": "Not saved", "Skipped": "Skipped"}
            choice = st.segmented_control(
                "Filter by status", list(options), default=list(options)[0],
                key="bulk_filter", label_visibility="collapsed")
        with q_col:
            query = st.text_input("Search", key="bulk_query",
                                  placeholder="Search reference, team or text",
                                  label_visibility="collapsed")
        wanted = options.get(choice or list(options)[0], "all")
        df = pd.DataFrame(results)
        if df.empty:
            st.info("No rows were routed.")
            return
        if wanted != "all":
            df = df[df["status"] == wanted]
        if query:
            q = query.strip().lower()
            mask_rows = df[["reference", "team", "issue", "complaint",
                            "tracking_id"]].apply(
                lambda col: col.astype(str).str.lower().str.contains(
                    q, regex=False)).any(axis=1)
            df = df[mask_rows]
        df = df.assign(confidence=(pd.to_numeric(df["confidence"], errors="coerce") * 100).round(0),
                       status=df["status"].map({"Routed": "Automatically classified",
                                                "Under review": "Needs review"}).fillna(df["status"]))
        st.dataframe(
            df[["reference", "complaint", "team", "issue", "confidence",
                "status", "tracking_id"]],
            hide_index=True, width="stretch", height=420,
            column_config={
                "reference": st.column_config.TextColumn("Reference"),
                "complaint": st.column_config.TextColumn("Complaint",
                                                         width="large"),
                "team": st.column_config.TextColumn("Team"),
                "issue": st.column_config.TextColumn("Issue"),
                "confidence": st.column_config.ProgressColumn(
                    "Confidence", min_value=0, max_value=100, format="%d%%"),
                "status": st.column_config.TextColumn("Status"),
                "tracking_id": st.column_config.TextColumn("Tracking ID"),
            })
        st.caption(f"Showing {len(df):,} of {len(results):,} input rows. "
                   f"Detected identifiers are masked; other personal details may remain.")


def render_bulk_tab() -> None:
    intro("A whole inbox. One workflow.", f"Upload CSV or XLSX (up to {bulk.MAX_ROWS:,} rows and 10 MB). Every input row receives an outcome.")
    run = st.session_state.get("bulk_run")
    with st.container(key="card_bulk_input"):
        html_block(panel_title("Import complaints", "CSV / XLSX"))
        st.download_button("CSV template", bulk.TEMPLATE_CSV, file_name="claricase_template.csv", mime="text/csv")
        types = ["csv", "xlsx"] if bulk.excel_supported() else ["csv"]
        upload = st.file_uploader("Upload complaints", type=types, key="bulk_upload")
        if upload is not None:
            try:
                df = bulk.read_upload(upload.name, upload.getvalue())
                columns = list(df.columns)
                text_col = st.selectbox("Complaint text column", columns, index=columns.index(bulk.guess_text_column(df)))
                refs = [None] + [c for c in columns if c != text_col]
                ref_col = st.selectbox("Your reference column", refs, format_func=lambda c: c or "(none)")
                sig = bulk.upload_signature(upload.getvalue(), text_col, ref_col)
                if run and run["sig"] != sig:
                    st.session_state.pop("bulk_run", None)
                    run = None
                if st.button(f"Route {len(df):,} complaints", type="primary"):
                    ids = st.session_state.setdefault("batch_ids", {})
                    job_id = ids.setdefault(sig, uuid.uuid4().hex)
                    get_batch_runner().start(job_id, df[text_col].astype(str).tolist(),
                        df[ref_col].astype(str).tolist() if ref_col else None, predict, store)
                    st.session_state["bulk_run"] = {"sig": sig, "job_id": job_id}
                    st.rerun()
            except (bulk.BulkError, ValueError, RuntimeError) as exc:
                st.session_state.pop("bulk_run", None)
                run = None
                st.error(str(exc))
    with st.expander("Resume a previous batch"):
        receipt = st.text_input("Private batch receipt", max_chars=32)
        if st.button("Open batch"):
            try:
                get_batch_runner().read(receipt)
                st.session_state["resumed_batch"] = receipt
            except (ValueError, FileNotFoundError):
                st.error("Batch receipt not found.")
    active_job = run["job_id"] if run else st.session_state.get("resumed_batch")
    if active_job:
        render_batch(active_job)


# ---------------------------------------------------------------- track
def handle_track() -> None:
    raw = st.session_state["tracking_input"].strip()
    st.session_state["tracking_input"] = ""
    if not raw:
        st.session_state["track_result"] = None
        return
    tracking_id = normalise_tracking_id(raw)
    client = getattr(st.context, "ip_address", None) or "local"
    if not track_limits.allow(client):
        st.session_state["track_result"] = {"kind": "error"}
        return
    if production() and len(tracking_id) < 29:
        st.session_state["track_result"] = {"kind": "not_found", "id": "provided"}
        return
    try:
        found = store.get(tracking_id)
    except Exception:
        st.session_state["track_result"] = {"kind": "error"}
        return
    st.session_state["track_result"] = (
        {"kind": "not_found", "id": tracking_id} if found is None
        else {"kind": "found", "row": found})


def timeline(found: dict, submitted: str) -> str:
    done, todo = theme.ACCENT, theme.LINE
    route = found.get("route")
    team = esc(found["team_name"])
    conf = found.get("confidence")
    conf_txt = f"{conf:.0%} original model confidence" if conf is not None else ""
    steps = [("Received", submitted, done),
             ("Detected identifiers masked", "Some details may remain", done)]
    if route == "auto":
        steps += [("Automatically classified", conf_txt, done),
                  (f"Suggested: {team}", "No external delivery confirmed", done)]
    elif route == "review" and found.get("status") == "Assigned":
        reviewed = found.get("reviewed_at")
        when = (f"{datetime.fromisoformat(str(reviewed)):%b %d, %Y, %H:%M} UTC"
                if reviewed else "")
        steps += [("Sent for specialist review", conf_txt, done),
                  ("Reviewed by a specialist", when, done),
                  (f"Suggested: {team}", "No external delivery confirmed", done)]
    elif route == "review":
        steps += [("Sent for specialist review", conf_txt, done),
                  ("Team confirmed", f"Most likely the {team}", todo)]
    else:
        steps += [(f"Suggested: {team}", "No external delivery confirmed", done)]
    items = []
    for i, (title, sub, color) in enumerate(steps):
        last = i == len(steps) - 1
        line = "transparent" if last else (
            theme.ACCENT_SOFT if steps[i + 1][2] == done else theme.LINE)
        items.append(
            f'<li><div class="cc-tl-rail"><span class="cc-tl-dot" '
            f'style="background:{color}"></span><span class="cc-tl-line" '
            f'style="background:{line}"></span></div><div class="cc-tl-body">'
            f'<div class="cc-tl-title">{title}</div><div class="cc-muted">'
            f'{esc(sub)}</div></div></li>')
    return f'<ol class="cc-tl" aria-label="Timeline">{"".join(items)}</ol>'


def render_track_tab() -> None:
    intro("Pick up where you left off",
          "Enter the tracking ID shown after submission or in the bulk export.")
    form_col, help_col = st.columns([1.2, 1])
    with help_col:
        html_block('<div class="cc-hint"><b>A receipt, not a public case file.</b><br>Your tracking ID reveals the current team, issue and review status. The complaint text stays in the reviewer workspace.</div>')
    with form_col, st.container(key="card_track_form"):
        html_block(panel_title("Find your complaint", "PRIVATE LOOKUP"))
        st.caption("Use the receipt saved after submission. Keep it private.")
        with st.form("track", border=False):
            c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
            with c1:
                st.text_input("Tracking ID", key="tracking_input",
                              placeholder="Your private CC- tracking ID", max_chars=80,
                              label_visibility="collapsed")
            with c2:
                st.form_submit_button("Look up", type="primary",
                                      on_click=handle_track, width="stretch")

    tracked = st.session_state.get("track_result")
    if tracked is None:
        return
    if tracked["kind"] == "error":
        st.error("We couldn't look up this complaint. Please try again in a "
                 "moment.")
        return
    if tracked["kind"] == "not_found":
        st.error(f"No complaint found with tracking ID {tracked['id']}.")
        return

    found = tracked["row"]
    submitted_at = datetime.fromisoformat(found["submitted_at"])
    submitted = f"{submitted_at:%b %d, %Y, %H:%M} UTC"
    with st.container(key="card_track_result"):
        html_block(f'<div class="cc-ph"><span class="cc-id">'
                   f'{esc(found["tracking_id"])}</span><span>Submitted '
                   f'{submitted}</span></div>')
        t_col, d_col = st.columns([1, 1.4], gap="large")
        with t_col:
            html_block('<div class="cc-label">History</div>'
                       + timeline(found, submitted))
        with d_col:
            team_label = ("Most likely team"
                          if found.get("status") == "Under review" else "Team")
            rows = [("Status", status_mark(found["status"])),
                    (team_label, f'<b>{esc(found["team_name"])}</b>')]
            if found.get("issue_label"):
                rows.append(("Issue", esc(issue_name(found["issue_label"]))))
            items = "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in rows)
            html_block(f'<dl class="cc-kv" style="margin-top:14px">{items}</dl>')
            stored = found.get("explanation")
            summary = stored.get("consumer_summary") \
                if isinstance(stored, dict) else None
            html_block('<div class="cc-label">Why this team</div>')
            st.write(summary or "No explanation is available for this "
                                "complaint.")
            st.caption("For privacy, complaint text is available only to reviewers.")
            if found.get("issue_status") == "unresolved":
                st.info("The issue still requires specialist review.")


# ---------------------------------------------------------------- page
def reset_on_tab_change() -> None:
    # Preserve drafts and results across navigation.
    pass


html_block(theme.top_bar())
html_block(theme.workspace_hero())
html_block('<div class="cc-pipeline"><i aria-hidden="true"></i>Active pipeline: ' + esc(pipeline_name()) + '</div>')

single_tab, bulk_tab, track_tab = st.tabs(
    ["Single complaint", "Bulk upload", "Track"],
    key="active_tab", on_change=reset_on_tab_change)

with single_tab:
    render_single_tab()
with bulk_tab:
    render_bulk_tab()
with track_tab:
    render_track_tab()

html_block('<div class="cc-footer"><span>Clear-cut complaints are classified '
           'automatically; flagged decisions await specialist review.</span>'
           f'<span>{"" if store.persistent else "Local mode: complaints are "
                    "saved on this machine only · "}ClariCase</span></div>')
