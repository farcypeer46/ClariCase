"""Provider tests must never inherit a developer's live credentials."""
import os

import pytest


@pytest.fixture(autouse=True)
def isolated_service_environment(monkeypatch):
    for key in list(os.environ):
        if key.startswith("ISSUE_") or key in {"CLARICASE_SERVICE_TOKEN", "CLARICASE_ENV", "OTEL_EXPORTER_OTLP_ENDPOINT"}:
            monkeypatch.delenv(key, raising=False)
