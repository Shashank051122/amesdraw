"""Explanation and follow-up chat orchestration over Ollama / Groq / OpenRouter."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from backend.llm.router import LLMRouter


def stream_explanation(
    client: Any,
    prediction: dict[str, Any],
    model: str | None = None,
    provider: str | None = None,
) -> Iterator[str]:
    """Stream plain-English explanation chunks for a prediction object."""
    if isinstance(client, LLMRouter):
        return client.explain_result(prediction, model=model, provider=provider)
    return client.explain_result(prediction, model=model)


def stream_chat(
    client: Any,
    prediction: dict[str, Any],
    messages: list[dict[str, str]],
    model: str | None = None,
    provider: str | None = None,
) -> Iterator[str]:
    """Stream follow-up chat response chunks anchored on the prediction JSON."""
    if isinstance(client, LLMRouter):
        return client.chat_followup(prediction, messages, model=model, provider=provider)
    return client.chat_followup(prediction, messages, model=model)
