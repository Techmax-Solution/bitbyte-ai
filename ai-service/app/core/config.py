"""Centralized configuration.

All tunables live here rather than being read from the environment at point of
use, so that model choice, thresholds and timeouts are auditable in one place.
"""

from functools import lru_cache

from pydantic import AliasChoices, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# The published default. Fine on a laptop, an open door anywhere else, so the
# service refuses to start with it outside a local environment.
DEFAULT_INTERNAL_API_KEY = "dev-only-change-me"
LOCAL_ENVIRONMENTS = frozenset({"local", "test", "ci"})


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    environment: str = "local"
    debug: bool = False
    api_v1_prefix: str = "/api/v1"

    # Shared secret for Laravel -> AI calls. The frontend never calls this
    # service directly, so a service token is sufficient for MVP.
    internal_api_key: str = Field(default=DEFAULT_INTERNAL_API_KEY)

    # Port 5433 because 5432 is commonly taken by another local Postgres.
    database_url: str = "postgresql+psycopg://lumina:lumina@localhost:5433/lumina_ai"
    redis_url: str = "redis://localhost:6379/0"

    # Model providers. Defaults target the latest Claude models; the provider
    # abstraction in app/providers keeps these swappable.
    generation_model: str = "claude-sonnet-5"
    reasoning_model: str = "claude-opus-5"
    # 1536 is the native size of text-embedding-3-small. It is baked into the
    # pgvector column, so changing it means re-embedding every chunk; the column
    # and this value must always agree.
    embedding_dimensions: int = 1536
    model_timeout_seconds: int = 60
    model_max_retries: int = 3

    # Quality gates. Extraction below this confidence must not back scored
    # assessment (PRD 18).
    assessment_confidence_threshold: float = 0.75
    ocr_min_confidence: float = 0.60

    # Retrieval defaults. Course/topic filtering happens before the model sees
    # context, so these bound candidates, not final context size.
    retrieval_top_k: int = 12
    retrieval_min_score: float = 0.35

    job_max_attempts: int = 3
    job_visibility_timeout_seconds: int = 900

    # Upload limits. These exist to protect the course map more than the
    # server: a textbook uploaded as course material swamps the lecturer's
    # own slides in retrieval and would have Phase 3 proposing 200 topics for
    # a 12-topic course. The PRD requires that an over-limit file explain the
    # limit and suggest splitting rather than simply refusing (PRD 21).
    # OCR fallback. Only used on PDF pages that yield no text at all; a PDF
    # with a text layer is always read locally, which testing showed is both
    # free and higher-confidence than OCR.
    # Embeddings, via Azure OpenAI. Kept on Azure because the subscription and
    # credit already exist there; the provider interface means swapping to
    # Voyage or OpenAI direct is a config change rather than a rewrite.
    azure_openai_endpoint: str = ""
    azure_openai_key: str = ""
    azure_openai_embedding_deployment: str = "text-embedding-3-small"
    azure_openai_api_version: str = "2024-10-21"

    azure_docint_endpoint: str = ""
    azure_docint_key: str = ""
    ocr_enabled: bool = True

    # Laravel remote-driver contract (AI_PROCESSING_MODE=remote).
    laravel_service_token: str = Field(
        default="",
        validation_alias=AliasChoices("AI_SERVICE_TOKEN", "laravel_service_token"),
    )
    callback_secret: str = Field(
        default="",
        validation_alias=AliasChoices("AI_CALLBACK_SECRET", "callback_secret"),
    )
    callback_tolerance_seconds: int = 300

    max_file_bytes: int = 50 * 1024 * 1024
    max_pages: int = 300
    large_document_warning_pages: int = 150


    @model_validator(mode="after")
    def _refuse_the_default_key_outside_local(self) -> "Settings":
        """Fail to start rather than serve on a key that is published.

        This value is in .env.example and in the repository, so anything
        deployed with it is readable by anyone who can read the source. A
        warning would be the wrong response: warnings are for things that might
        be a problem, and this is one by definition. Failing at boot means it
        is found on the first deploy rather than in an incident.
        """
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
