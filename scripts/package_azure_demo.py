"""Build a small, explicit deployment archive without datasets or local secrets.

Build web/dist first. Run with --output DIRECTORY. Optional --domain HOSTNAME
also writes private environment files. Add --public for a demo without a login;
otherwise a separate presenter login file is created. Private files are never
placed in the deployment archive.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import tarfile

ROOT = Path(__file__).resolve().parents[1]


def deployment_files(root=ROOT):
    required = ["docs/metrics/improved_model_1/model.joblib",
                "data/processed/team_mapping.csv", "data/processed/issue_mapping.csv",
                "deploy/azure/Dockerfile", "deploy/azure/Dockerfile.dockerignore",
                "deploy/azure/compose.yml", "deploy/azure/Caddyfile",
                "deploy/azure/requirements.lock", "deploy/azure/bootstrap.sh", "deploy/azure/start.sh",
                "deploy/azure/README.md", "deploy/azure/compose.llm.yml",
                "src/app/migrations/20261205_workspace_reliability.sql",
                "scripts/migrate_workspace_to_supabase.py"]
    paths = [root / name for name in required]
    for folder in ["src", "data/preparation", "platform/shared/src/claricase_platform_shared",
                   "platform/services/issue-api/src/issue_api"]:
        paths.extend((root / folder).rglob("*.py"))
    paths.extend(p for p in (root / "web/dist").rglob("*") if p.is_file())
    if not (root / "web/dist/index.html").is_file():
        raise RuntimeError("Run npm ci and npm run build in web/ first")
    for path in paths:
        if not path.is_file() or path.is_symlink():
            raise RuntimeError(f"Missing or unsafe deployment file: {path.relative_to(root)}")
    return sorted(set(paths))


def private_file(path, content):
    with open(path, "x", opener=lambda p, flags: os.open(p, flags, 0o600)) as handle:
        handle.write(content)


def configure_login(directory, domain, issue_env=None, *, public=False):
    if not re.fullmatch(r"(?=.{1,253}$)[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?", domain) or ".." in domain:
        raise ValueError("Supply the demo's DNS hostname, without a scheme or path")
    env = directory / ".env"
    login = directory / "presenter-credentials.txt"
    if env.exists() or login.exists():
        raise FileExistsError("Deployment login already exists; it was not overwritten")
    password = secrets.token_urlsafe(32) if not public else None
    login_settings = "CLARICASE_DEMO_PUBLIC=true\n" if public else (
        "CLARICASE_DEMO_USER=presenter\n"
        f"CLARICASE_DEMO_PASSWORD_SHA256={hashlib.sha256(password.encode()).hexdigest()}\n"
    )
    service = ""
    if issue_env is not None:
        from dotenv import dotenv_values
        settings = dotenv_values(issue_env)
        if not settings.get("ISSUE_API_KEY") or not settings.get("ISSUE_MODEL") or not settings.get("CLARICASE_SERVICE_TOKEN"):
            raise ValueError("The issue env requires its provider key, model, and service token")
        if (directory / ".issue.env").exists():
            raise FileExistsError("Private issue configuration already exists; not overwritten")
        service = f"CLARICASE_SERVICE_TOKEN={settings['CLARICASE_SERVICE_TOKEN']}\n"
        private_file(directory / ".issue.env", Path(issue_env).read_text())
    private_file(env, f"CLARICASE_DOMAIN={domain}\nCLARICASE_PUBLIC_ORIGIN=https://{domain}\n"
                     + login_settings + service)
    if not public:
        private_file(login, f"URL: https://{domain}\nUsername: presenter\nPassword: {password}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--domain")
    parser.add_argument("--public", action="store_true", help="Serve the shared demo without a visitor login")
    parser.add_argument("--issue-env", type=Path, help="Private issue-service env; copied separately, never archived")
    args = parser.parse_args()
    if args.issue_env and not args.domain:
        parser.error("--issue-env requires --domain")
    if args.public and not args.domain:
        parser.error("--public requires --domain")
    args.output.mkdir(parents=True, exist_ok=True, mode=0o700)
    files = deployment_files()
    manifest = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    archive = args.output / "claricase-demo.tar.gz"
    with tarfile.open(archive, "w:gz") as target:
        for path in files:
            target.add(path, arcname="claricase-demo/" + str(path.relative_to(ROOT)), recursive=False)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    if args.domain:
        configure_login(args.output, args.domain, args.issue_env, public=args.public)
    print(f"Prepared {len(files)} files; archive size {archive.stat().st_size / 1024**2:.1f} MiB")
    print(archive)
    if args.domain:
        print("Private configuration saved separately; no credentials printed.")
        if args.public:
            print("Public demo: visitors do not need a username or password.")


if __name__ == "__main__":
    main()
