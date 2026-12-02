from __future__ import annotations

from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="GATEWAY_", extra="ignore")

    provider_priority: str = "gemini,openai,ollama"
    provider_timeout_seconds: float = Field(default=30.0, gt=0)
    provider_max_retries: int = Field(default=2, ge=0, le=5)
    circuit_failure_threshold: int = Field(default=3, ge=1)
    circuit_recovery_seconds: float = Field(default=30.0, gt=0)

    database_url: str = "postgresql+asyncpg://gateway:gateway@localhost:5433/llm_gateway"
    redis_url: str = "redis://localhost:6380/0"
    default_rate_limit_per_minute: int = Field(default=60, ge=1)
    default_monthly_token_budget: int = Field(default=1_000_000, ge=0)
    default_monthly_cost_budget_usd: float = Field(default=25.0, ge=0)
    default_input_cost_per_million_usd: float = Field(default=0.50, ge=0)
    default_output_cost_per_million_usd: float = Field(default=3.00, ge=0)
    exact_cache_ttl_seconds: int = Field(default=3600, ge=1)
    semantic_cache_ttl_seconds: int = Field(default=86400, ge=1)
    semantic_cache_threshold: float = Field(default=0.91, ge=0, le=1)
    semantic_cache_enabled: bool = True
    embedding_model: str = "intfloat/multilingual-e5-small"
    embedding_dimensions: int = Field(default=384, ge=1)
    embedding_timeout_seconds: float = Field(default=10.0, gt=0)
    otlp_traces_endpoint: str | None = None
    otel_service_name: str = "llm-gateway"

    openai_api_key: SecretStr | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    gemini_api_key: SecretStr | None = None
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    gemini_model: str = "gemini-3-flash-preview"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"

    @property
    def priority(self) -> list[str]:
        return [item.strip().lower() for item in self.provider_priority.split(",") if item.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
