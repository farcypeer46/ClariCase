"""Start local UI, reusing only explicitly configured issue-provider credentials.

Reads repository .env if present. If ISSUE_* configuration is complete, starts
the real issue service on loopback and connects the UI. Never uses mock mode
implicitly and never prints credentials. Ctrl-C shuts down child processes.
"""
import os
from pathlib import Path
import subprocess
import sys
import time

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]


if __name__ == "__main__":
    load_dotenv(ROOT / ".env", override=False)
    env = dict(os.environ)
    env.setdefault("CLARICASE_ENV", "development")
    env.setdefault("CLARICASE_ALLOW_LOCAL_ADMIN", "true")
    env.setdefault("CLARICASE_LOG_DIR", str(ROOT / "data/app/local-run"))
    children = []
    try:
        if env.get("ISSUE_API_KEY") and env.get("ISSUE_MODEL") and not env.get("CLARICASE_ISSUE_URL"):
            env["ISSUE_BACKEND"] = "openai_compat"
            port = env.get("ISSUE_LOCAL_PORT", "8081")
            child = subprocess.Popen([sys.executable, "-m", "uvicorn", "issue_api.main:app",
                       "--host", "127.0.0.1", "--port", port], cwd=ROOT, env=env)
            children.append(child)
            url = f"http://127.0.0.1:{port}"
            for _ in range(40):
                if child.poll() is not None:
                    raise RuntimeError("Issue service failed to start")
                try:
                    if httpx.get(url + "/healthz", timeout=1).is_success:
                        env["CLARICASE_ISSUE_URL"] = url
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(.25)
            else:
                raise RuntimeError("Issue service did not become ready")
        print("Starting local app. Issue service:", "configured" if env.get("CLARICASE_ISSUE_URL") else "not configured (SVM demo)", flush=True)
        ui = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "streamlit_app.py",
              "--server.address", "127.0.0.1", "--server.port", "8501",
              "--server.headless", "true", "--browser.gatherUsageStats", "false"], cwd=ROOT, env=env)
        children.append(ui)
        ui.wait()
    except KeyboardInterrupt:
        pass
    finally:
        for child in reversed(children):
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
