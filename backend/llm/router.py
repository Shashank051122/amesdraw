"""Multi-provider LLM router: local Ollama first on Mac, with Groq and OpenRouter cloud fallbacks."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from backend.config import Settings
from backend.llm.client import OllamaClient, OllamaError
from backend.llm.cloud_client import (
    GROQ_CURATED_MODELS,
    OPENROUTER_CURATED_MODELS,
    CloudLLMClient,
)


class LLMRouter:
    """Routes LLM calls across Ollama (local), Groq, and OpenRouter."""

    def __init__(self, settings: Settings) -> None:
        self.default_preference = settings.llm_provider
        self.ollama = OllamaClient(
            host=settings.ollama_host,
            default_model=settings.ollama_model,
            timeout=settings.ollama_timeout,
            system_prompt_path=settings.prompt_path,
        )
        self.groq = CloudLLMClient(
            provider="groq",
            base_url="https://api.groq.com/openai/v1",
            api_key=settings.groq_api_key,
            default_model=settings.groq_model,
            curated_models=GROQ_CURATED_MODELS,
            timeout=min(settings.ollama_timeout, 60),
            system_prompt_path=settings.prompt_path,
        )
        self.openrouter = CloudLLMClient(
            provider="openrouter",
            base_url="https://openrouter.ai/api/v1",
            api_key=settings.openrouter_api_key,
            default_model=settings.openrouter_model,
            curated_models=OPENROUTER_CURATED_MODELS,
            timeout=min(settings.ollama_timeout, 60),
            system_prompt_path=settings.prompt_path,
        )

    def _clients(self) -> dict[str, Any]:
        return {
            "ollama": self.ollama,
            "groq": self.groq,
            "openrouter": self.openrouter,
        }

    def resolve_provider(self, preferred: str | None = None) -> tuple[str, Any]:
        """Select the active provider client based on preference and live availability."""
        choice = (preferred or self.default_preference or "auto").strip().lower()
        clients = self._clients()

        if choice in clients:
            client = clients[choice]
            if not client.is_reachable():
                if choice == "ollama":
                    raise OllamaError("Local Ollama server is not reachable.")
                raise OllamaError(f"{choice.capitalize()} API key is not configured.")
            return choice, client

        # Auto order: Local Ollama first (for Mac), then Groq, then OpenRouter.
        if self.ollama.is_reachable():
            return "ollama", self.ollama
        if self.groq.is_reachable():
            return "groq", self.groq
        if self.openrouter.is_reachable():
            return "openrouter", self.openrouter

        raise OllamaError(
            "No AI provider is available. Start Ollama locally or configure GROQ_API_KEY / OPENROUTER_API_KEY."
        )

    def is_reachable(self, provider: str | None = None) -> bool:
        """Return True if the selected (or any auto) AI provider is ready."""
        try:
            self.resolve_provider(provider)
            return True
        except OllamaError:
            return False

    def list_models(self, provider: str | None = None) -> list[str]:
        """Return models for the active provider."""
        try:
            _, client = self.resolve_provider(provider)
            return client.list_models()
        except OllamaError:
            return []

    def status_snapshot(self) -> dict[str, Any]:
        """Build full multi-provider status payload for GET /api/status."""
        ollama_models = self.ollama.list_models()
        ollama_up = bool(ollama_models) or self.ollama.is_reachable()

        groq_models = self.groq.list_models() if self.groq.configured else []
        openrouter_models = self.openrouter.list_models() if self.openrouter.configured else []

        active_provider: str | None = None
        try:
            active_provider, _ = self.resolve_provider(self.default_preference)
        except OllamaError:
            active_provider = None

        providers = {
            "ollama": {
                "label": "Ollama (Local)",
                "available": ollama_up,
                "models": ollama_models,
                "default_model": self.ollama.default_model,
            },
            "groq": {
                "label": "Groq",
                "available": self.groq.configured,
                "models": groq_models,
                "default_model": self.groq.default_model,
            },
            "openrouter": {
                "label": "OpenRouter",
                "available": self.openrouter.configured,
                "models": openrouter_models,
                "default_model": self.openrouter.default_model,
            },
        }

        active_models = (
            providers[active_provider]["models"] if active_provider else []
        )
        active_default = (
            providers[active_provider]["default_model"]
            if active_provider
            else self.ollama.default_model
        )

        return {
            "ollama_up": ollama_up,
            "ollama_model": self.ollama.default_model,
            "models_available": active_models if active_models else ollama_models,
            "ai_ready": active_provider is not None,
            "llm_provider": self.default_preference,
            "active_provider": active_provider,
            "active_model": active_default,
            "providers": providers,
        }

    def explain_result(
        self,
        prediction_json: dict[str, Any],
        model: str | None = None,
        provider: str | None = None,
    ) -> Iterator[str]:
        _, client = self.resolve_provider(provider)
        return client.explain_result(prediction_json, model=model)

    def chat_followup(
        self,
        prediction_json: dict[str, Any],
        history: list[dict[str, str]],
        model: str | None = None,
        provider: str | None = None,
    ) -> Iterator[str]:
        _, client = self.resolve_provider(provider)
        return client.chat_followup(prediction_json, history, model=model)

    def name_to_smiles(
        self,
        name: str,
        model: str | None = None,
        provider: str | None = None,
    ) -> tuple[str, str]:
        _, client = self.resolve_provider(provider)
        return client.name_to_smiles(name, model=model)
