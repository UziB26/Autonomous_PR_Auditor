"""Application configuration loaded via pydantic-settings."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the Autonomous PR & Codebase Auditor."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    LLM_API_KEY: str = ""
    LLM_BASE_URL: str = "https://api.deepseek.com/v1"
    LLM_MODEL: str = "deepseek-chat"
    GITHUB_TOKEN: str = ""
    GITHUB_WEBHOOK_SECRET: str = ""
    REPO_ROOT: Path = Path(".")
    MAX_TOOL_ITERATIONS: int = Field(default=4, ge=1, le=20)
    MIN_CONFIDENCE_THRESHOLD: float = Field(default=0.75, ge=0.0, le=1.0)

    @property
    def resolved_repo_root(self) -> Path:
        """Return the canonical absolute path to the configured repository root."""
        return self.REPO_ROOT.expanduser().resolve()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
