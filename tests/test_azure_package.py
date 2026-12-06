import hashlib
import stat

import pytest

from scripts.package_azure_demo import ROOT, configure_login, deployment_files


def test_private_login_is_strong_owner_only_and_never_overwritten(tmp_path):
    configure_login(tmp_path, "demo.example")
    login = (tmp_path / "presenter-credentials.txt").read_text()
    password = login.split("Password: ")[1].strip()
    assert len(password) >= 40
    env = (tmp_path / ".env").read_text()
    assert password not in env
    assert hashlib.sha256(password.encode()).hexdigest() in env
    for name in (".env", "presenter-credentials.txt"):
        assert stat.S_IMODE((tmp_path / name).stat().st_mode) == 0o600
    with pytest.raises(FileExistsError):
        configure_login(tmp_path, "demo.example")
    assert (tmp_path / "presenter-credentials.txt").read_text() == login


def test_issue_configuration_stays_separate_and_shares_service_token(tmp_path):
    provider = tmp_path / "provider.env"
    provider.write_text("ISSUE_API_KEY=fixture-only\nISSUE_MODEL=test\nCLARICASE_SERVICE_TOKEN=fixture-service\n")
    dest = tmp_path / "output"
    dest.mkdir()
    configure_login(dest, "demo.example", provider)
    assert "fixture-service" in (dest / ".env").read_text()
    assert "fixture-only" not in (dest / ".env").read_text()
    assert (dest / ".issue.env").read_text() == provider.read_text()
    assert stat.S_IMODE((dest / ".issue.env").stat().st_mode) == 0o600


def test_public_demo_does_not_generate_visitor_credentials(tmp_path):
    configure_login(tmp_path, "demo.example", public=True)
    env = (tmp_path / ".env").read_text()
    assert "CLARICASE_DEMO_PUBLIC=true" in env
    assert "PASSWORD" not in env and "DEMO_USER" not in env
    assert not (tmp_path / "presenter-credentials.txt").exists()
    assert stat.S_IMODE((tmp_path / ".env").stat().st_mode) == 0o600


def test_package_excludes_runtime_and_secrets():
    # Run after the frontend build: inspect the actual release allowlist.
    if not (ROOT / "web/dist/index.html").is_file():
        pytest.skip("Build the frontend before checking the release allowlist")
    files = deployment_files()
    names = [str(path) for path in files]
    assert not any("/data/app/" in name or "/.streamlit/" in name for name in names)
    assert not any(path.name.startswith(".env") or path.name == ".issue.env" for path in files)
    assert sum(path.name == "model.joblib" for path in files) == 1
    assert any(path.name == "compose.llm.yml" for path in files)
