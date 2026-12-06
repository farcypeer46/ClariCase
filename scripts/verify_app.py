"""Run app regressions and every serving API suite without training or paid calls.

    python scripts/verify_app.py
"""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SUITES = [
    ["tests/test_app_bulk.py", "tests/test_app_eda.py", "tests/test_app_highlight.py",
     "tests/test_storage.py", "tests/test_pii.py", "tests/test_safety_gate.py",
     "tests/test_improved_model_1_predict.py", "tests/test_utils_labels.py",
     "tests/test_app_reliability.py", "tests/test_batch_jobs.py", "tests/test_web_api.py",
     "tests/test_demo_api.py", "tests/test_issue_recovery.py",
     "tests/test_supabase_workspace.py", "tests/test_azure_package.py"],
    ["platform/shared/tests"],
] + [[f"platform/services/{name}/tests"] for name in
     ("router", "svm-api", "embed-api", "ensemble-api", "agentic-api", "issue-api")]


if __name__ == "__main__":
    env = dict(os.environ)
    # Never allow a developer's provider credentials to turn CI into paid calls.
    for key in list(env):
        if key.startswith(("CLARICASE_", "ISSUE_", "EXPLAIN_", "AGENTIC_", "AIC_", "GROQ_", "OPENAI_", "SUPABASE_")):
            del env[key]
    env["CLARICASE_ENV"] = "development"
    # Imports must not reload the developer's private configuration during tests.
    env["PYTHON_DOTENV_DISABLED"] = "1"
    env["CLARICASE_LOG_DIR"] = str(ROOT / "data/app/verification-logs")
    for suite in SUITES:
        subprocess.run([sys.executable, "-m", "pytest", *suite, "-q"], cwd=ROOT,
                       env=env, check=True)
