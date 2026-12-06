"""Run the React studio and its Python bridge on loopback only.

    .venv/bin/python scripts/run_studio.py

Loads the repository .env without printing credentials. This launcher does not
start an LLM provider, install packages, or replace the existing Streamlit app.
"""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
API_URL = "http://127.0.0.1:8100"
STUDIO_URL = "http://127.0.0.1:5173"


def stop_child(child: subprocess.Popen) -> None:
    """Stop the child process group, including Vite's npm-launched process."""
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        child.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        child.wait(timeout=5)


def main() -> int:
    load_dotenv(ROOT / ".env", override=False)
    env = dict(os.environ)
    mode = env.get("CLARICASE_ENV", "development").strip().lower()
    if mode not in ("development", "dev", "local"):
        print("The studio launcher is for local development only. Use CLARICASE_ENV=development.", file=sys.stderr)
        return 1
    env["CLARICASE_ENV"] = "development"
    env.setdefault("CLARICASE_LOG_DIR", str(ROOT / "data/app/studio-logs"))
    npm = shutil.which("npm")
    if npm is None:
        print("Node.js and npm are required. Install Node.js, then run npm ci in web/.", file=sys.stderr)
        return 1
    if not (WEB / "node_modules" / "vite").exists():
        print("Frontend dependencies are missing. Run npm ci in web/ first.", file=sys.stderr)
        return 1

    children: list[subprocess.Popen] = []
    try:
        api = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "src.app.web_api:app", "--host", "127.0.0.1", "--port", "8100"],
            cwd=ROOT, env=env, start_new_session=True,
        )
        children.append(api)
        with httpx.Client(timeout=1, trust_env=False) as client:
            for _ in range(80):
                if api.poll() is not None:
                    raise RuntimeError("The Python API could not start. Check its startup output above.")
                try:
                    if client.get(API_URL + "/api/health").is_success:
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(.25)
            else:
                raise RuntimeError("The Python API did not become ready on port 8100.")
        frontend = subprocess.Popen(
            [npm, "run", "dev", "--", "--host", "127.0.0.1", "--port", "5173", "--strictPort"],
            cwd=WEB, env=env, start_new_session=True,
        )
        children.append(frontend)
        print(f"ClariCase studio: {STUDIO_URL}\nPython API: {API_URL}\nPress Ctrl-C to stop both. The Streamlit app is unchanged.", flush=True)
        while all(child.poll() is None for child in children):
            time.sleep(.5)
        failed = next(child for child in children if child.poll() is not None)
        return failed.returncode or 0
    except KeyboardInterrupt:
        return 0
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    finally:
        for child in reversed(children):
            stop_child(child)


if __name__ == "__main__":
    raise SystemExit(main())
