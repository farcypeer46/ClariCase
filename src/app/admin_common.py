"""Shared pieces of the admin pages (/admin and /review): storage, sign-in
and the navigation between them. Signing in on one page signs in on both,
because the flag lives in st.session_state."""

from __future__ import annotations

import hmac
import html
import os
import time

import streamlit as st
from streamlit.errors import StreamlitAPIException

from src.app import eda, routes
from src.app.storage import make_store
from src.app.settings import production
from src.app.security import login_limits

CACHE_TTL_S = 60

PAGES = (("pages/admin.py", "Analytics"), ("pages/review.py", "Review queue"))


def html_block(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


@st.cache_resource
def get_store():
    return make_store(st.secrets)


@st.cache_data(ttl=CACHE_TTL_S, show_spinner="Loading complaints…")
def load():
    """All recent complaints as a frame. Shared by both admin pages, so
    load.clear() after an assignment refreshes both."""
    return eda.to_frame(get_store().fetch_recent())


def admin_password() -> str | None:
    pw = os.environ.get("CLARICASE_ADMIN_PASSWORD")
    if not pw:
        try:
            pw = st.secrets["admin"]["password"]
        except Exception:
            pw = None
    return pw or None


def check_access(store) -> bool:
    now = time.time()
    if st.session_state.get("admin_ok") and now < st.session_state.get("admin_expires", 0):
        st.caption("Signed in as " + st.session_state.get("reviewer", "reviewer"))
        if st.button("Sign out", key="admin_logout"):
            for key in ("admin_ok", "admin_expires", "reviewer"):
                st.session_state.pop(key, None)
            st.rerun()
        return True
    st.session_state.pop("admin_ok", None)
    password = admin_password()
    try:
        users = dict(st.secrets["admin"]["users"])
    except (KeyError, FileNotFoundError, TypeError):
        users = {}
    if production() and not users:
        st.error("Production requires named reviewer accounts in admin.users.")
        return False
    if not password and not users:
        if not production() and os.getenv("CLARICASE_ALLOW_LOCAL_ADMIN") == "true":
            st.session_state["reviewer"] = "local development reviewer"
            st.warning("Local development access; do not expose this server publicly.")
            return True
        st.error("Admin access requires configured credentials.")
        return False
    with st.form("admin_login", border=False):
        username = st.text_input("Username") if users else "shared admin"
        entered = st.text_input("Password", type="password")
        ok = st.form_submit_button("Sign in", type="primary")
    if ok:
        address = getattr(st.context, "ip_address", None) or "unknown"
        if not login_limits.allow(address):
            st.error("Too many attempts. Try again in five minutes.")
            return False
        expected = users.get(username, "") if users else password
        if expected and hmac.compare_digest(entered.encode(), str(expected).encode()):
            st.session_state.update(admin_ok=True, admin_expires=now + 1800, reviewer=username)
            st.rerun()
        st.error("Incorrect credentials.")
    return False


def nav_slot():
    """Reserve the page-link row in the brand bar; call right after top_bar
    and fill it with nav() once the data (and pending count) is loaded."""
    return st.container(key="cc_nav", horizontal=True, gap="small",
                        horizontal_alignment="right")


_ROUTES = {"admin.py": routes.admin, "review.py": routes.review, "complaints.py": routes.complaints}


def page_link(page: str, label: str, icon: str | None = None) -> None:
    """Link to another admin page without losing the sign-in.

    Links go to the Page objects registered in src/app/routes.py, so no file
    path has to be matched. If that still fails, a plain link is shown
    instead of crashing; it reloads the app, so the admin signs in again."""
    name = os.path.basename(page)
    try:
        st.page_link(_ROUTES[name](), label=label, icon=icon)
    except (StreamlitAPIException, KeyError):
        url = os.path.splitext(name)[0]
        html_block(f'<a class="cc-navlink" href="{url}" target="_self">'
                   f'{html.escape(label)}</a>')


def nav(slot, pending: int | None = None) -> None:
    with slot:
        for page, label in PAGES:
            if page.endswith("review.py") and pending:
                label = f"{label} · {pending:,}"
            page_link(page, label)
