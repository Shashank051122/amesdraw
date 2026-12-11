"""Application configuration loaded from environment variables and .env."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


def _base_dir() -> Path:
    return Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    """Centralized immutable configuration for AmesDraw."""

    base_dir: Path
    data_dir: Path
    models_dir: Path
    frontend_dir: Path
    templates_dir: Path
    prompt_path: Path
    ollama_host: str
    ollama_model: str
    ollama_timeout: int
    host: str
    port: int
    default_threshold: float
    log_level: str
    llm_provider: str = "auto"
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"
    openrouter_api_key: str = ""
    openrouter_model: str = "openrouter/free"
    max_body_bytes: int = 20 * 1024
    rate_limit_per_min: int = 30
    pubchem_timeout: int = 8

    @classmethod
    def from_env(cls, env_file: Path | None = None) -> Settings:
        """Load settings from optional .env file and process environment."""
        base = _base_dir()
        target_env = env_file if env_file is not None else base / ".env"
        if target_env.exists():
            load_dotenv(target_env, override=False)

        raw_timeout = os.getenv("OLLAMA_TIMEOUT", "120")
        raw_port = os.getenv("PORT") or os.getenv("AMESDRAW_PORT", "5050")
        raw_threshold = os.getenv("AMESDRAW_DEFAULT_THRESHOLD", "0.50")
        provider = os.getenv("LLM_PROVIDER", "auto").strip().lower()
        if provider not in {"auto", "ollama", "groq", "openrouter"}:
            provider = "auto"

        return cls(
            base_dir=base,
            data_dir=base / "data",
            models_dir=base / "models",
            frontend_dir=base / "frontend",
            templates_dir=base / "backend" / "templates",
            prompt_path=base / "backend" / "llm" / "prompts" / "explain_system.txt",
            ollama_host=os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/"),
            ollama_model=os.getenv("OLLAMA_MODEL", "qwen3:8b"),
            ollama_timeout=max(1, int(raw_timeout)),
            llm_provider=provider,
            groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
            groq_model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip()
            or "llama-3.3-70b-versatile",
            openrouter_api_key=os.getenv("OPENROUTER_API_KEY", "").strip(),
            openrouter_model=os.getenv("OPENROUTER_MODEL", "openrouter/free").strip()
            or "openrouter/free",
            host=os.getenv("AMESDRAW_HOST", "127.0.0.1"),
            port=int(raw_port),
            default_threshold=float(raw_threshold),
            log_level=os.getenv("AMESDRAW_LOG_LEVEL", "INFO").upper(),
        )
