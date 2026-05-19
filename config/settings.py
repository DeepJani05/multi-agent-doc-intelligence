"""Centralized settings loaded from environment variables / .env file."""
from __future__ import annotations

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All runtime configuration.

    Loaded from the environment first, then `.env` as a fallback. Every value
    is required for production but can be stubbed in tests via env overrides.
    """

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Azure OpenAI
    azure_openai_endpoint: str = Field(default="https://example.openai.azure.com/")
    azure_openai_key: str = Field(default="test-key")
    azure_openai_deployment: str = Field(default="gpt-4")
    azure_embedding_deployment: str = Field(default="text-embedding-3-large")
    azure_openai_api_version: str = Field(default="2024-08-01-preview")

    # Azure AI Search
    azure_search_endpoint: str = Field(default="https://example.search.windows.net")
    azure_search_key: str = Field(default="test-key")
    azure_search_index: str = Field(default="documents")

    # Azure Storage
    azure_storage_connection_string: str = Field(default="UseDevelopmentStorage=true")
    azure_lake_container: str = Field(default="canonical-docs")

    # Azure SQL
    azure_sql_connection_string: str = Field(
        default="Driver={ODBC Driver 18 for SQL Server};Server=tcp:localhost,1433"
    )

    # API
    jwt_secret: str = Field(default="dev-secret-change-me")
    jwt_algorithm: str = "HS256"
    jwt_ttl_minutes: int = 60

    # Observability
    application_insights_connection_string: str | None = None
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
