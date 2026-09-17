"""Shared test configuration.

Tests run against the in-memory job store so they need no Redis. FastAPI's
dependency_overrides is used rather than monkeypatching, because the router
captured the dependency callable at import time.
"""

import pytest

from app.jobs.dependencies import get_job_store
from app.jobs.store import InMemoryJobStore
from app.main import app


@pytest.fixture(autouse=True)
def isolated_job_store():
    store = InMemoryJobStore()
    app.dependency_overrides[get_job_store] = lambda: store
    yield store
    app.dependency_overrides.clear()


@pytest.fixture(autouse=True)
def no_network_ocr(monkeypatch):
    """Keep the suite off the network.

    Tests must not call a paid API: it makes them slow, flaky, and dependent on
    credentials that only exist on one machine. Tests that exercise OCR inject
    their own fake provider.
    """
    from app.providers.ocr import NullOcr

    monkeypatch.setattr("app.extraction.pdf.get_ocr_provider", lambda: NullOcr())
