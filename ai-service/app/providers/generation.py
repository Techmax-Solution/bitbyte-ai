"""Text generation provider."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import structlog

from app.core.config import get_settings

logger = structlog.get_logger(__name__)


class GenerationUnavailable(Exception):
    """Raised when generation is attempted without a configured provider."""


@dataclass
class GenerationRequest:
    """One prompt, with the material it is allowed to draw on."""

    instructions: str
    sources: list[str] = field(default_factory=list)
    max_output_tokens: int = 2048
    temperature: float = 0.0


@dataclass
class GenerationResult:
    """What a provider returned, and whether it returned anything at all."""

    text: str = ""
    model: str = ""
    finish_reason: str = "none"

    @property
    def is_empty(self) -> bool:
        return not self.text.strip()


class GenerationProvider(Protocol):
    """Anything that can turn a prompt into text."""

    @property
    def is_configured(self) -> bool: ...

    def generate(self, request: GenerationRequest) -> GenerationResult: ...


class NullGeneration:
    """The provider used when none is configured."""

    @property
    def is_configured(self) -> bool:
        return False

    def generate(self, request: GenerationRequest) -> GenerationResult:
        logger.debug(
            "generation.skipped",
            reason="no_provider_configured",
            sources=len(request.sources),
        )
        return GenerationResult(finish_reason="no_provider")


def get_generation_provider() -> GenerationProvider:
    """The configured provider, or the no-op one."""
    settings = get_settings()

    if settings.azure_openai_endpoint and settings.azure_openai_key:
        # No chat deployment is configured, so there is nothing to build yet.
        # Saying so beats returning a client that fails on first call.
        logger.info(
            "generation.provider_not_wired",
            detail="azure openai credentials present but no chat deployment set",
        )

    return NullGeneration()
