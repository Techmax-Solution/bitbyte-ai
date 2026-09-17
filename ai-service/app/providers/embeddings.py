"""Embedding provider.

Behind an interface so the model can change without touching retrieval. Changing
provider must never require re-uploading or re-extracting a document: embeddings
are regenerated from stored retrieval chunks.

Every provider reports its model name and dimensions, which are stored on each
chunk. Mixing vectors from different models in one index would silently corrupt
similarity search, so the index records what produced it.
"""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass, field
from typing import Protocol

import structlog

from app.core.config import get_settings

logger = structlog.get_logger(__name__)


class EmbeddingUnavailable(Exception):
    """The provider is not configured or cannot be reached.

    Distinct from "the text could not be embedded": one is operational and may
    resolve on retry, the other is a property of the input.
    """


@dataclass
class EmbeddingBatch:
    """Vectors for one batch of texts, with the cost of producing them."""

    vectors: list[list[float]]
    model: str
    dimensions: int
    prompt_tokens: int = 0
    duration_seconds: float = 0.0
    metadata: dict[str, object] = field(default_factory=dict)


class EmbeddingProvider(Protocol):
    """Turns text into vectors for similarity search."""

    @property
    def is_configured(self) -> bool: ...

    @property
    def model(self) -> str: ...

    @property
    def dimensions(self) -> int: ...

    def embed(self, texts: list[str]) -> EmbeddingBatch: ...


class AzureOpenAIEmbeddings:
    """Azure OpenAI embeddings.

    Chosen because the subscription and credit already exist there, keeping the
    number of vendors down. The provider interface means moving to Voyage or
    OpenAI direct is a configuration change rather than a rewrite.
    """

    def __init__(
        self,
        endpoint: str | None = None,
        key: str | None = None,
        deployment: str | None = None,
    ) -> None:
        settings = get_settings()
        self._endpoint = (endpoint or settings.azure_openai_endpoint).strip()
        self._key = (key or settings.azure_openai_key).strip()
        self._deployment = (
            deployment or settings.azure_openai_embedding_deployment
        ).strip()
        self._api_version = settings.azure_openai_api_version
        self._dimensions = settings.embedding_dimensions

    @property
    def is_configured(self) -> bool:
        return bool(self._endpoint and self._key and self._deployment)

    @property
    def model(self) -> str:
        return self._deployment

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed(self, texts: list[str]) -> EmbeddingBatch:
        if not self.is_configured:
            raise EmbeddingUnavailable(
                "Azure OpenAI endpoint, key or deployment missing"
            )
        if not texts:
            return EmbeddingBatch(
                vectors=[], model=self.model, dimensions=self.dimensions
            )

        try:
            from openai import APIError, AzureOpenAI, RateLimitError
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise EmbeddingUnavailable("openai package is not installed") from exc

        client = AzureOpenAI(
            azure_endpoint=self._endpoint,
            api_key=self._key,
            api_version=self._api_version,
            max_retries=get_settings().model_max_retries,
            timeout=get_settings().model_timeout_seconds,
        )

        started = time.perf_counter()
        try:
            response = client.embeddings.create(model=self._deployment, input=texts)
        except RateLimitError as exc:
            # Transient by definition; the caller decides whether to back off.
            raise EmbeddingUnavailable("rate_limited") from exc
        except APIError as exc:
            raise EmbeddingUnavailable(type(exc).__name__) from exc
        except Exception as exc:  # noqa: BLE001 - unknown transport failures
            raise EmbeddingUnavailable(type(exc).__name__) from exc

        vectors = [item.embedding for item in response.data]
        duration = time.perf_counter() - started

        logger.info(
            "embeddings.completed",
            provider="azure-openai",
            model=self._deployment,
            count=len(vectors),
            tokens=getattr(response.usage, "prompt_tokens", 0),
            duration_seconds=round(duration, 3),
        )
        return EmbeddingBatch(
            vectors=vectors,
            model=self._deployment,
            dimensions=len(vectors[0]) if vectors else self._dimensions,
            prompt_tokens=getattr(response.usage, "prompt_tokens", 0),
            duration_seconds=duration,
        )


class HashingEmbeddings:
    """Deterministic local embeddings, used when no provider is configured.

    Not a semantic model: it hashes token trigrams into a fixed vector space.
    Similar text produces similar vectors because shared tokens hash to shared
    dimensions, which is enough to exercise indexing, ranking and the whole
    retrieval pipeline offline and in tests.

    It is deliberately weak at paraphrase. That is acceptable here because the
    hybrid retriever also runs lexical search, and because the product's
    correctness properties - course isolation, evidence sufficiency, citation
    validity - do not depend on embedding quality. Real semantic retrieval
    arrives the moment credentials are configured.
    """

    MODEL = "hashing-local-v1"

    def __init__(self, dimensions: int | None = None) -> None:
        self._dimensions = dimensions or get_settings().embedding_dimensions

    @property
    def is_configured(self) -> bool:
        return True

    @property
    def model(self) -> str:
        return self.MODEL

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed(self, texts: list[str]) -> EmbeddingBatch:
        started = time.perf_counter()
        vectors = [self._vector(text) for text in texts]
        return EmbeddingBatch(
            vectors=vectors,
            model=self.MODEL,
            dimensions=self._dimensions,
            duration_seconds=time.perf_counter() - started,
        )

    def _vector(self, text: str) -> list[float]:
        """Hash tokens and their bigrams into a normalised vector."""
        vector = [0.0] * self._dimensions
        tokens = _tokenise(text)

        # Bigrams as well as unigrams, so word order carries a little signal.
        features = tokens + [
            f"{a}_{b}" for a, b in zip(tokens, tokens[1:], strict=False)
        ]
        for feature in features:
            digest = hashlib.sha256(feature.encode("utf-8")).digest()
            slot = int.from_bytes(digest[:4], "big") % self._dimensions
            # Sign from a second byte range so features can cancel rather than
            # only accumulate, which keeps unrelated texts further apart.
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[slot] += sign

        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            return vector
        return [value / norm for value in vector]


def _tokenise(text: str) -> list[str]:
    """Lowercase alphanumeric tokens, preserving code and formula characters."""
    import re

    return re.findall(r"[a-z0-9_+\-*/=<>]+", text.lower())


def get_embedding_provider() -> EmbeddingProvider:
    """Return the configured provider, falling back to local hashing.

    The fallback keeps the whole pipeline runnable and testable without
    credentials. It is reported in logs and stored on every chunk, so vectors
    produced this way are never mistaken for semantic ones.
    """
    azure = AzureOpenAIEmbeddings()
    if azure.is_configured:
        return azure

    logger.warning(
        "embeddings.using_local_fallback",
        reason="Azure OpenAI is not configured",
        model=HashingEmbeddings.MODEL,
    )
    return HashingEmbeddings()
