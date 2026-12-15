"""Configuration loader and schema validation for Jarvis.

Uses safe YAML loading and Pydantic models for type validation.
Strictly rejects hardcoded secrets or malformed configuration.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


class ConfigurationError(Exception):
    """Raised when configuration file is missing, invalid, or violates security policies."""


class ProviderConfig(BaseModel):
    """Configuration for an individual LLM provider."""

    enabled: bool = True
    base_url: str | None = None
    model: str = Field(min_length=1)
    api_key_env: str | None = None

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, v: str | None) -> str | None:
        if v is not None:
            v = v.strip()
            if not (v.startswith("http://") or v.startswith("https://")):
                raise ValueError("base_url must start with http:// or https://")
        return v


class GenerationConfig(BaseModel):
    """Generation parameters for LLM providers."""

    temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    max_output_tokens: int = Field(default=1024, gt=0, le=32768)


class CircuitBreakerConfig(BaseModel):
    """Circuit breaker configuration."""

    failure_threshold: int = Field(default=3, ge=1, le=100)
    cooldown_seconds: int = Field(default=60, ge=1, le=3600)


class LLMConfig(BaseModel):
    """LLM orchestration configuration."""

    primary_provider: str = Field(min_length=1)
    cloud_fallback_order: list[str] = Field(default_factory=list)
    local_fallback: str | None = "ollama"
    request_timeout_seconds: int = Field(default=30, gt=0, le=300)
    max_retries_per_provider: int = Field(default=1, ge=0, le=5)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    circuit_breaker: CircuitBreakerConfig = Field(default_factory=CircuitBreakerConfig)
    providers: dict[str, ProviderConfig] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_provider_references(self) -> LLMConfig:
        if self.primary_provider not in self.providers:
            raise ValueError(
                f"primary_provider '{self.primary_provider}' is not defined under llm.providers"
            )
        for fb in self.cloud_fallback_order:
            if fb not in self.providers:
                raise ValueError(
                    f"cloud_fallback provider '{fb}' is not defined under llm.providers"
                )
        if self.local_fallback and self.local_fallback not in self.providers:
            raise ValueError(
                f"local_fallback provider '{self.local_fallback}' is not defined under llm.providers"
            )
        if not any(p.enabled for p in self.providers.values()):
            raise ValueError("At least one provider under llm.providers must have enabled: true")
        return self


class LoggingConfig(BaseModel):
    """Logging configuration."""

    level: str = Field(default="INFO")
    log_dir: str = Field(default="logs")
    diagnostic_file: str = Field(default="jarvis.log")
    audit_file: str = Field(default="audit.log")
    redact_secrets: bool = Field(default=True)

    @field_validator("level")
    @classmethod
    def validate_level(cls, v: str) -> str:
        valid_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper_v = v.upper().strip()
        if upper_v not in valid_levels:
            raise ValueError(f"Invalid log level '{v}'. Allowed: {sorted(valid_levels)}")
        return upper_v


class SecurityConfig(BaseModel):
    """Security and safety gate configuration."""

    allowed_fs_roots: list[str] = Field(default_factory=lambda: ["./workspace", "./notes"])
    app_allowlist: list[str] = Field(default_factory=lambda: ["chrome", "notepad", "calc"])
    require_confirmation_for_sensitive: bool = True
    # Sensitive tools a direct rule-router command may run without a confirmation prompt.
    direct_command_auto_approve: list[str] = Field(default_factory=lambda: ["open_app"])


class GraphConfig(BaseModel):
    """LangGraph orchestration settings (jarvis/graph)."""

    max_steps: int = Field(default=6, ge=1, le=50)
    total_timeout_seconds: float = Field(default=60, gt=0, le=3600)
    max_tools: int = Field(default=8, ge=1, le=64)
    always_tools: list[str] = Field(default_factory=lambda: ["get_time", "search_documents"])
    history_max_messages: int = Field(default=16, ge=1, le=500)
    checkpoint_path: str = Field(default="./workspace/checkpoints.db", min_length=1)

    @field_validator("always_tools")
    @classmethod
    def no_mcp_tools_always(cls, v: list[str]) -> list[str]:
        mcp = [n for n in v if n.startswith("mcp_")]
        if mcp:
            raise ValueError(f"MCP client tools cannot be in graph.always_tools: {mcp}")
        return v


class EmbedderConfig(BaseModel):
    """Embedding model used by RAG."""

    provider: Literal["ollama", "sentence_transformers", "hash"] = "ollama"
    model: str = Field(default="bge-m3", min_length=1)
    base_url: str = "http://127.0.0.1:11434"

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, v: str) -> str:
        v = v.strip()
        if not (v.startswith("http://") or v.startswith("https://")):
            raise ValueError("embedder.base_url must start with http:// or https://")
        return v


class RagConfig(BaseModel):
    """Retrieval-augmented generation over local files (jarvis/rag)."""

    enabled: bool = True
    db_path: str = Field(default="./workspace/rag.db", min_length=1)
    sources: list[str] = Field(default_factory=lambda: ["./workspace", "./notes"])
    extensions: list[str] = Field(default_factory=lambda: [".txt", ".md", ".pdf", ".docx", ".py", ".json", ".csv"])
    max_file_mb: float = Field(default=10, gt=0, le=500)
    chunk_size: int = Field(default=800, ge=100, le=8000)
    chunk_overlap: int = Field(default=100, ge=0, le=2000)
    embedder: EmbedderConfig = Field(default_factory=EmbedderConfig)
    top_k: int = Field(default=4, ge=1, le=50)
    candidate_k: int = Field(default=20, ge=1, le=500)
    rrf_k: int = Field(default=60, ge=1, le=1000)

    @field_validator("extensions")
    @classmethod
    def normalize_extensions(cls, v: list[str]) -> list[str]:
        return [e.lower() if e.startswith(".") else f".{e.lower()}" for e in v]

    @model_validator(mode="after")
    def validate_sizes(self) -> RagConfig:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("rag.chunk_overlap must be smaller than rag.chunk_size")
        if self.candidate_k < self.top_k:
            raise ValueError("rag.candidate_k must be at least rag.top_k")
        return self


_MCP_NAME = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


class McpServerConfig(BaseModel):
    """Orvis as an MCP server (jarvis/mcp/server.py)."""

    exposed_tools: list[str] = Field(default_factory=lambda: [
        "get_time", "get_date", "calculator", "find_file", "list_folder",
        "search_documents", "recall", "list_reminders",
    ])
    # Sensitive tools listed in exposed_tools are exposed only if also listed here.
    allow_sensitive: list[str] = Field(default_factory=list)
    host: str = "127.0.0.1"
    port: int = Field(default=8765, ge=1, le=65535)

    @field_validator("host")
    @classmethod
    def validate_loopback(cls, v: str) -> str:
        if v.strip().lower() not in LOOPBACK_HOSTS:
            raise ValueError(f"mcp.server.host must be a loopback address {sorted(LOOPBACK_HOSTS)}, got '{v}'")
        return v.strip()


class McpClientServerEntry(BaseModel):
    """One external MCP server whose tools Orvis may use."""

    enabled: bool = True
    transport: Literal["stdio", "streamable_http"] = "stdio"
    command: str | None = None
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] | None = None
    url: str | None = None
    risk: Literal["safe", "sensitive"] = "sensitive"
    allowed_tools: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_transport(self) -> McpClientServerEntry:
        if self.transport == "stdio" and not self.command:
            raise ValueError("stdio MCP servers need 'command'")
        if self.transport == "streamable_http":
            if not self.url or not self.url.startswith(("http://", "https://")):
                raise ValueError("streamable_http MCP servers need an http(s) 'url'")
        return self


class McpClientConfig(BaseModel):
    servers: dict[str, McpClientServerEntry] = Field(default_factory=dict)
    result_max_chars: int = Field(default=4000, ge=100, le=100_000)

    @field_validator("servers")
    @classmethod
    def validate_server_names(cls, v: dict[str, McpClientServerEntry]) -> dict[str, McpClientServerEntry]:
        for name in v:
            if not _MCP_NAME.match(name):
                raise ValueError(f"MCP server name '{name}' may only use letters, digits, '_' and '-'")
        return v


class McpConfig(BaseModel):
    server: McpServerConfig = Field(default_factory=McpServerConfig)
    client: McpClientConfig = Field(default_factory=McpClientConfig)


class JarvisConfig(BaseModel):
    """Top-level configuration schema for Jarvis."""

    version: str = "1.0"
    llm: LLMConfig
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    security: SecurityConfig = Field(default_factory=SecurityConfig)
    graph: GraphConfig = Field(default_factory=GraphConfig)
    rag: RagConfig = Field(default_factory=RagConfig)
    mcp: McpConfig = Field(default_factory=McpConfig)

    @model_validator(mode="after")
    def validate_rag_sources_inside_allowed_roots(self) -> JarvisConfig:
        from jarvis.core.security import PathValidator, SecurityViolationError

        if "sources" not in self.rag.model_fields_set:
            # Not set explicitly: index exactly the allowed roots (default ./workspace and ./notes),
            # so older settings files with narrower roots keep validating.
            self.rag.sources = list(self.security.allowed_fs_roots)
        validator = PathValidator(allowed_roots=self.security.allowed_fs_roots)
        for source in self.rag.sources:
            try:
                validator.validate_path(source)
            except SecurityViolationError as exc:
                raise ValueError(
                    f"rag.sources entry '{source}' is outside security.allowed_fs_roots "
                    f"{self.security.allowed_fs_roots}: {exc}"
                ) from exc
        return self


# Common patterns for hardcoded secrets that must NOT be present in YAML
_SUSPICIOUS_SECRET_PATTERNS = [
    re.compile(r"^sk-[A-Za-z0-9_-]{20,}$"),  # OpenAI/compatible API keys
    re.compile(r"^sk-or-v1-[A-Za-z0-9_-]{20,}$"),  # OpenRouter API keys
    re.compile(r"^Bearer\s+[A-Za-z0-9_.-]+", re.IGNORECASE),
]


def _scan_for_secrets(data: Any, path: str = "") -> None:
    """Recursively inspect parsed YAML structure to detect accidental secrets."""
    if isinstance(data, dict):
        for k, v in data.items():
            curr_path = f"{path}.{k}" if path else str(k)
            # Disallow literal secret keys like 'api_key', 'token', 'password'
            # with non-env-variable string values
            if str(k).lower() in ("api_key", "secret", "password", "token", "auth_token"):
                if isinstance(v, str) and not v.startswith("${") and len(v.strip()) > 8:
                    raise ConfigurationError(
                        f"Found literal secret in configuration at '{curr_path}'. "
                        "Never put raw secrets in YAML. Use OS keyring or environment variables."
                    )
            _scan_for_secrets(v, curr_path)
    elif isinstance(data, list):
        for i, item in enumerate(data):
            _scan_for_secrets(item, f"{path}[{i}]")
    elif isinstance(data, str):
        for pattern in _SUSPICIOUS_SECRET_PATTERNS:
            if pattern.search(data.strip()):
                raise ConfigurationError(
                    f"Configuration value at '{path}' looks like an API key. "
                    "Never store secrets in YAML files."
                )


def load_config(config_path: str | Path | None = None) -> JarvisConfig:
    """Load, validate, and return the Jarvis configuration.

    Args:
        config_path: Optional path to the YAML configuration file.
            If None, checks JARVIS_CONFIG_PATH env var, then defaults to
            'jarvis/config/settings.yaml'.

    Returns:
        Validated JarvisConfig instance.

    Raises:
        ConfigurationError: If the file is missing, contains invalid YAML,
            fails schema validation, or contains hardcoded secrets.
    """
    if config_path is None:
        config_path = os.environ.get("JARVIS_CONFIG_PATH", "jarvis/config/settings.yaml")

    path = Path(config_path)
    if not path.is_file():
        raise ConfigurationError(
            f"Configuration file not found at: {path.resolve()}. "
            "Please ensure jarvis/config/settings.yaml exists."
        )

    try:
        with open(path, "r", encoding="utf-8") as f:
            raw_data = yaml.safe_load(f)
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"Malformed YAML in '{path}': {exc}") from exc
    except Exception as exc:
        raise ConfigurationError(f"Failed to read configuration from '{path}': {exc}") from exc

    if not isinstance(raw_data, dict):
        raise ConfigurationError(
            f"Invalid configuration root in '{path}'. Expected a YAML mapping/dictionary."
        )

    # Security check: ensure no secrets are stored directly in YAML
    _scan_for_secrets(raw_data)

    try:
        return JarvisConfig.model_validate(raw_data)
    except Exception as exc:
        raise ConfigurationError(f"Configuration validation failed for '{path}':\n{exc}") from exc
