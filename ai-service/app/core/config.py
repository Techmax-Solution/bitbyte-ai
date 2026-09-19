"""Centralized configuration."""

from functools import lru_cache

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Published, so the service refuses to start with it outside a local environment.
DEFAULT_INTERNAL_API_KEY = "dev-only-change-me"
LOCAL_ENVIRONMENTS = frozenset({"local", "test", "ci"})


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    environment: str = "local"
    debug: bool = False
    api_v1_prefix: str = "/api/v1"

    # Laravel -> AI only. The frontend never calls this service directly.
    internal_api_key: str = Field(default=DEFAULT_INTERNAL_API_KEY)

    # Port 5433 because 5432 is commonly taken by another local Postgres.
    database_url: str = "postgresql+psycopg://bitbyte:bitbyte@localhost:5433/bitbyte_ai"
    redis_url: str = "redis://localhost:6379/0"

    # The provider abstraction in app/providers keeps these swappable.
    generation_model: str = "claude-sonnet-5"
    reasoning_model: str = "claude-opus-5"
    # Baked into the pgvector column: changing it means re-embedding every chunk.
    embedding_dimensions: int = 1536
    model_timeout_seconds: int = 60
    model_max_retries: int = 3

    # Extraction below this must not back scored assessment (PRD 18).
    assessment_confidence_threshold: float = 0.75
    ocr_min_confidence: float = 0.60

    # Filtering happens first, so these bound candidates, not final context size.
    retrieval_top_k: int = 12
    retrieval_min_score: float = 0.35

    job_max_attempts: int = 3
    job_visibility_timeout_seconds: int = 900

    # Embeddings run on Azure because the credit is there; the provider
    # interface makes swapping to Voyage or OpenAI direct a config change.
    azure_openai_endpoint: str = ""
    azure_openai_key: str = ""
    azure_openai_embedding_deployment: str = "text-embedding-3-small"
    azure_openai_api_version: str = "2024-10-21"

    # A fallback for PDF pages with no text at all. A text layer is read
    # locally, which is free and higher-confidence than OCR.
    azure_docint_endpoint: str = ""
    azure_docint_key: str = ""
    ocr_enabled: bool = True

    # A textbook swamps the lecturer's slides and has Phase 3 proposing 200 topics.
    # An over-limit file explains and suggests splitting (PRD 21).
    max_file_bytes: int = 50 * 1024 * 1024
    max_pages: int = 300
    large_document_warning_pages: int = 150

    @model_validator(mode="after")
    def _refuse_the_default_key_outside_local(self) -> "Settings":
        """Fail to start rather than serve on a key that is published."""
        if (
            self.internal_api_key == DEFAULT_INTERNAL_API_KEY
            and self.environment.lower() not in LOCAL_ENVIRONMENTS
        ):
            raise ValueError(
                "INTERNAL_API_KEY is still the published default while "
                f"ENVIRONMENT={self.environment!r}. Generate one with: "
                "python -c \"import secrets; print(secrets.token_urlsafe(32))\""
            )
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
