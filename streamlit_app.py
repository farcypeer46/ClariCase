"""ClariCase entrypoint: registers the pages and runs the one requested.

    streamlit run streamlit_app.py

/          complaint intake (complaints.py)
/admin     admin analytics (pages/admin.py)
/review    admin review queue (pages/review.py)

The admin pages are not linked from the complaint page; navigation is hidden.
"""

import sys
from pathlib import Path

# Make `src` importable however the host starts the app.
ROOT = str(Path(__file__).resolve().parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import streamlit as st  # noqa: E402

from src.app import routes  # noqa: E402
from src.app.settings import production
import os

if production():
    required = ("CLARICASE_PRODUCT_URL", "CLARICASE_ISSUE_URL", "CLARICASE_SERVICE_TOKEN", "CLARICASE_JOB_DIR")
    missing = [key for key in required if not os.getenv(key)]
    if missing:
        st.error("Production configuration missing: " + ", ".join(missing))
        st.stop()


st.navigation(routes.all_pages(), position="hidden").run()
