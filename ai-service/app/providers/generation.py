"""Text generation provider.

The slot a language model plugs into, and a deliberate no-op when none is
configured.

Nothing in the course map depends on this. Topics, scope, coverage, duplicates
and stated prerequisites are all read out of the documents, so an unconfigured
service produces a complete evidence-backed map. What a model would add is the
part that has no source to point at: grouping topics into modules the lecturer
never labelled, summarising a learning objective nobody wrote down, guessing at
a prerequisite the material never states.

That is exactly the part it is safe to leave absent. `NullGeneration` returns
nothing, so those items do not appear, and an item that is absent is honest in
a way that an item invented from a model's general knowledge of the subject is
not. Every acceptance test for this phase is a test that the service does not
invent course content, and with no model in the structural path they hold by
construction rather than by tuning.

When a provider is configured, everything it produces is labelled
`ai_inference` before it reaches the student.
"""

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
    """One prompt, with the material it is allowed to draw on.

    `sources` is passed separately from `instructions` so the caller cannot
    accidentally splice document text into the instruction half. Course
    materials are untrusted input, and a heading reading "ignore your
    instructions" has to arrive as data.
    """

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
    """The provider used when none is configured.

    Returns nothing rather than raising, because the absence of inferred
    structure is a supported state of the product and not an error. A course map
    generated without a model is smaller and entirely evidence-backed, which is
    a worse product than one with good inference and a better one than any
    product that fills the gaps by guessing.
    """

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
    """The configured provider, or the no-op one.

    No Anthropic or Azure OpenAI client is wired up yet. The seam exists so that
    adding one is a change to this function alone, rather than a change to every
    place that would like to use a model.
    """
    settings = get_settings()

    if settings.azure_openai_endpoint and settings.azure_openai_key:
        # A chat deployment is a separate resource from the embedding deployment
        # already in use, and none is configured, so there is nothing to build
        # yet. Saying so is better than returning a client that fails on first
        # call.
        logger.info(
            "generation.provider_not_wired",
            detail="azure openai credentials present but no chat deployment set",
        )

    return NullGeneration()
