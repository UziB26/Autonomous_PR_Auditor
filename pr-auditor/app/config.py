"""Application configuration with enterprise multi-provider LLM auto-detection."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.schemas import Severity

LLMProviderName = Literal[
    "auto",
    "openai",
    "anthropic",
    "gemini",
    "deepseek",
    "openrouter",
    "azure",
    "ollama",
]
WireProtocol = Literal["openai_compat", "anthropic", "azure"]

DEFAULT_BASE_URLS: dict[str, str] = {
    "openai": "https://api.openai.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
    "deepseek": "https://api.deepseek.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "ollama": "http://localhost:11434/v1",
}

DEFAULT_MODELS: dict[str, str] = {
    "openai": "gpt-4.1",
    "anthropic": "claude-sonnet-4-5",
    "gemini": "gemini-2.5-pro",
    "deepseek": "deepseek-chat",
    "openrouter": "anthropic/claude-sonnet-4.5",
    "ollama": "qwen2.5-coder:14b",
}


@dataclass(frozen=True)
class ResolvedLLMConfig:
    """Normalized provider, protocol, credentials, and model configuration."""

    provider: str
    protocol: WireProtocol
    api_key: str
    base_url: str | None
    model: str
    api_version: str
    max_tokens: int


class Settings(BaseSettings):
    """Runtime settings for the Autonomous PR & Codebase Auditor.

    Supports plug-and-play configuration across OpenAI/Codex, Anthropic Claude,
    Google Gemini, DeepSeek, OpenRouter, Azure OpenAI, Ollama, and OpenAI-compatible
    enterprise gateways (e.g. LiteLLM, vLLM, Portkey).
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Unified LLM configuration (works for any provider)
    LLM_PROVIDER: LLMProviderName = "auto"
    LLM_API_KEY: str = ""
    LLM_BASE_URL: str = ""
    LLM_MODEL: str = ""
    LLM_API_VERSION: str = "2024-10-21"
    LLM_MAX_TOKENS: int = Field(default=4096, ge=256, le=65536)
    LLM_MAX_RETRIES: int = Field(default=3, ge=0, le=10)
    LLM_RETRY_BASE_DELAY: float = Field(default=1.0, ge=0.0, le=30.0)

    # Optional standard vendor env var fallbacks (used only if LLM_API_KEY is unset)
    OPENAI_API_KEY: str = ""
    ANTHROPIC_API_KEY: str = ""
    GEMINI_API_KEY: str = ""
    DEEPSEEK_API_KEY: str = ""
    OPENROUTER_API_KEY: str = ""
    AZURE_OPENAI_API_KEY: str = ""

    # GitHub REST API & Webhook settings
    GITHUB_TOKEN: str = ""
    GITHUB_WEBHOOK_SECRET: str = ""

    # Repository & orchestration controls
    REPO_ROOT: Path = Path(".")
    MAX_TOOL_ITERATIONS: int = Field(default=4, ge=1, le=20)
    MIN_CONFIDENCE_THRESHOLD: float = Field(default=0.75, ge=0.0, le=1.0)

    @property
    def resolved_repo_root(self) -> Path:
        """Return the canonical absolute path to the configured repository root."""
        return self.REPO_ROOT.expanduser().resolve()

    def _detect_provider(self) -> str:
        """Infer provider from explicit setting, base URL, model name, or API key prefix."""
        if self.LLM_PROVIDER != "auto":
            return self.LLM_PROVIDER

        base_lower = self.LLM_BASE_URL.strip().lower()
        if base_lower:
            if "anthropic.com" in base_lower:
                return "anthropic"
            if "openai.azure.com" in base_lower or "cognitiveservices.azure.com" in base_lower:
                return "azure"
            if "generativelanguage.googleapis.com" in base_lower:
                return "gemini"
            if "openrouter.ai" in base_lower:
                return "openrouter"
            if "deepseek.com" in base_lower:
                return "deepseek"
            if "localhost:11434" in base_lower or "127.0.0.1:11434" in base_lower:
                return "ollama"
            return "openai"

        model_lower = self.LLM_MODEL.strip().lower()
        if model_lower:
            if "/" in model_lower:
                return "openrouter"
            if model_lower.startswith("claude"):
                return "anthropic"
            if model_lower.startswith("gemini"):
                return "gemini"
            if model_lower.startswith("deepseek"):
                return "deepseek"
            if model_lower.startswith(("gpt-", "o1", "o3", "o4", "codex", "chatgpt-")):
                return "openai"

        key = self.LLM_API_KEY.strip()
        if key:
            if key.startswith("sk-ant-"):
                return "anthropic"
            if key.startswith("sk-or-"):
                return "openrouter"
            if key.startswith(("AIza", "AQ.")):
                return "gemini"
            if key.startswith("sk-proj-"):
                return "openai"

        # Check vendor-specific API key env vars when LLM_API_KEY is unset.
        vendor_keys = [
            ("anthropic", self.ANTHROPIC_API_KEY),
            ("openai", self.OPENAI_API_KEY),
            ("gemini", self.GEMINI_API_KEY),
            ("openrouter", self.OPENROUTER_API_KEY),
            ("deepseek", self.DEEPSEEK_API_KEY),
            ("azure", self.AZURE_OPENAI_API_KEY),
        ]
        for provider_name, vendor_key in vendor_keys:
            if vendor_key.strip():
                return provider_name

        return "deepseek"

    def _resolve_api_key(self, provider: str) -> str:
        """Resolve the effective API key for the detected provider."""
        if self.LLM_API_KEY.strip():
            return self.LLM_API_KEY.strip()

        provider_key_map = {
            "anthropic": self.ANTHROPIC_API_KEY,
            "openai": self.OPENAI_API_KEY,
            "gemini": self.GEMINI_API_KEY,
            "deepseek": self.DEEPSEEK_API_KEY,
            "openrouter": self.OPENROUTER_API_KEY,
            "azure": self.AZURE_OPENAI_API_KEY,
        }
        vendor_key = provider_key_map.get(provider, "").strip()
        if vendor_key:
            return vendor_key
        if provider == "ollama":
            return "ollama"
        return ""

    def resolve_llm_config(self) -> ResolvedLLMConfig:
        """Resolve provider, wire protocol, API key, base URL, and model cleanly."""
        provider = self._detect_provider()
        api_key = self._resolve_api_key(provider)
        explicit_url = self.LLM_BASE_URL.strip()
        model = self.LLM_MODEL.strip() or DEFAULT_MODELS.get(provider, "deepseek-chat")

        if provider == "anthropic":
            protocol: WireProtocol = "anthropic"
            base_url: str | None = explicit_url or None
        elif provider == "azure":
            protocol = "azure"
            base_url = explicit_url or None
        else:
            protocol = "openai_compat"
            base_url = explicit_url or DEFAULT_BASE_URLS.get(provider, DEFAULT_BASE_URLS["openai"])

        return ResolvedLLMConfig(
            provider=provider,
            protocol=protocol,
            api_key=api_key,
            base_url=base_url,
            model=model,
            api_version=self.LLM_API_VERSION,
            max_tokens=self.LLM_MAX_TOKENS,
        )


DEFAULT_IGNORE_GLOBS: tuple[str, ...] = (
    "*.lock",
    "uv.lock",
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "poetry.lock",
    "Pipfile.lock",
    "Cargo.lock",
    "go.sum",
    "composer.lock",
    "*.min.js",
    "*.min.css",
    "*.map",
    "*.svg",
    "*.png",
    "*.jpg",
    "*.jpeg",
    "*.gif",
    "*.webp",
    "*.ico",
    "*.pdf",
    "*.pb.go",
    "*_pb2.py",
    "dist/*",
    "build/*",
)


class RepoAuditPolicy(BaseModel):
    """Repository-level audit policy loaded from `.pr-auditor.yml` / `.pr-auditor.yaml`."""

    ignore_paths: list[str] = Field(default_factory=list)
    custom_rules: list[str] = Field(default_factory=list)
    block_on_severities: list[Severity] = Field(
        default_factory=lambda: [Severity.CRITICAL, Severity.HIGH]
    )
    min_confidence_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    max_diff_chars: int = Field(default=60_000, ge=2_000, le=500_000)
    max_file_diff_chars: int = Field(default=15_000, ge=1_000, le=200_000)

    @property
    def all_ignore_globs(self) -> tuple[str, ...]:
        """Combine built-in generated/lockfile ignore globs with repo-defined patterns."""
        return (*DEFAULT_IGNORE_GLOBS, *self.ignore_paths)


def load_repo_policy(repo_root: Path) -> RepoAuditPolicy:
    """Load optional `.pr-auditor.yml` or `.pr-auditor.yaml` from repo_root safely."""
    base = repo_root.expanduser().resolve()
    for filename in (".pr-auditor.yml", ".pr-auditor.yaml"):
        policy_path = (base / filename).resolve()
        if not policy_path.is_relative_to(base) or not policy_path.is_file():
            continue
        raw = yaml.safe_load(policy_path.read_text(encoding="utf-8"))
        if raw is None:
            return RepoAuditPolicy()
        if not isinstance(raw, dict):
            raise ValueError(f"{filename} must define a YAML mapping at the top level.")
        return RepoAuditPolicy.model_validate(raw)
    return RepoAuditPolicy()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
