"""Shared test configuration."""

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
    """Keep the suite off the network."""
    from app.providers.ocr import NullOcr

    monkeypatch.setattr("app.extraction.pdf.get_ocr_provider", lambda: NullOcr())


@pytest.fixture(autouse=True)
def no_network_generation(monkeypatch):
    """Keep course map generation off any model provider."""
    from app.providers.generation import NullGeneration

    monkeypatch.setattr(
        "app.providers.generation.get_generation_provider", lambda: NullGeneration()
    )
    monkeypatch.setattr(
        "app.course_intelligence.proposal.get_generation_provider",
        lambda: NullGeneration(),
    )
