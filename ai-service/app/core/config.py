"""Centralized configuration.

All tunables live here rather than being read from the environment at point of
use, so that model choice, thresholds and timeouts are auditable in one place.
"""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    environment: str = "local"
    debug: bool = False
    api_v1_prefix: str = "/api/v1"

    # Shared secret for Laravel -> AI calls. The frontend never calls this
    # service directly, so a service token is sufficient for MVP.
    internal_api_key: str = Field(default="dev-only-change-me")

    database_url: str = "postgresql+psycopg://lumina:lumina@localhost:5432/lumina_ai"
    redis_url: str = "redis://localhost:6379/0"

    # Model providers. Defaults target the latest Claude models; the provider
    # abstraction in app/providers keeps these swappable.
    generation_model: str = "claude-sonnet-5"
    reasoning_model: str = "claude-opus-5"
    embedding_dimensions: int = 1024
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


@lru_cache
def get_settings() -> Settings:
    return Settings()
