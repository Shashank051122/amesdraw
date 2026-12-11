"""Request and response schemas and validation helpers for the HTTP API."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class ValidationError(ValueError):
    """Raised when an API request payload fails validation."""


def _optional_provider(data: dict[str, Any]) -> str | None:
    provider = data.get("provider")
    if provider is None:
        return None
    if not isinstance(provider, str):
        raise ValidationError("Field 'provider' must be a string when provided.")
    cleaned = provider.strip().lower()
    if cleaned not in {"auto", "ollama", "groq", "openrouter"}:
        raise ValidationError("Field 'provider' must be 'auto', 'ollama', 'groq', or 'openrouter'.")
    return cleaned


@dataclass(frozen=True)
class ResolveRequest:
    query: str
    model: str | None = None
    provider: str | None = None

    @classmethod
    def from_dict(cls, data: Any) -> ResolveRequest:
        if not isinstance(data, dict):
            raise ValidationError("Request body must be a JSON object.")
        query = data.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValidationError("Field 'query' must be a non-empty string.")
        model = data.get("model")
        if model is not None and not isinstance(model, str):
            raise ValidationError("Field 'model' must be a string when provided.")
        return cls(
            query=query.strip(),
            model=model.strip() if model else None,
            provider=_optional_provider(data),
        )


@dataclass(frozen=True)
class PredictRequest:
    smiles: str
    threshold: float = 0.5

    @classmethod
    def from_dict(cls, data: Any, default_threshold: float = 0.5) -> PredictRequest:
        if not isinstance(data, dict):
            raise ValidationError("Request body must be a JSON object.")
        smiles = data.get("smiles")
        if not isinstance(smiles, str) or not smiles.strip():
            raise ValidationError("Field 'smiles' must be a non-empty string.")
        raw_thresh = data.get("threshold", default_threshold)
        if not isinstance(raw_thresh, (int, float)) or isinstance(raw_thresh, bool):
            raise ValidationError("Field 'threshold' must be a number between 0.1 and 0.9.")
        threshold = float(raw_thresh)
        if not (0.1 <= threshold <= 0.9):
            raise ValidationError("Field 'threshold' must be between 0.1 and 0.9.")
        return cls(smiles=smiles.strip(), threshold=threshold)


@dataclass(frozen=True)
class ExplainRequest:
    prediction: dict[str, Any]
    model: str | None = None
    provider: str | None = None

    @classmethod
    def from_dict(cls, data: Any) -> ExplainRequest:
        if not isinstance(data, dict):
            raise ValidationError("Request body must be a JSON object.")
        prediction = data.get("prediction")
        if not isinstance(prediction, dict) or not prediction.get("smiles"):
            raise ValidationError("Field 'prediction' must be a prediction object containing 'smiles'.")
        model = data.get("model")
        if model is not None and not isinstance(model, str):
            raise ValidationError("Field 'model' must be a string when provided.")
        return cls(
            prediction=prediction,
            model=model.strip() if model else None,
            provider=_optional_provider(data),
        )


@dataclass(frozen=True)
class ChatRequest:
    prediction: dict[str, Any]
    messages: list[dict[str, str]]
    model: str | None = None
    provider: str | None = None

    @classmethod
    def from_dict(cls, data: Any) -> ChatRequest:
        if not isinstance(data, dict):
            raise ValidationError("Request body must be a JSON object.")
        prediction = data.get("prediction")
        if not isinstance(prediction, dict) or not prediction.get("smiles"):
            raise ValidationError("Field 'prediction' must be a prediction object containing 'smiles'.")
        raw_msgs = data.get("messages")
        if not isinstance(raw_msgs, list) or not raw_msgs:
            raise ValidationError("Field 'messages' must be a non-empty list.")
        cleaned: list[dict[str, str]] = []
        for msg in raw_msgs[-10:]:
            if not isinstance(msg, dict):
                raise ValidationError("Each chat message must be an object.")
            role = msg.get("role")
            content = msg.get("content")
            if role not in {"user", "assistant"}:
                raise ValidationError("Message 'role' must be 'user' or 'assistant'.")
            if not isinstance(content, str) or not content.strip():
                raise ValidationError("Message 'content' must be a non-empty string.")
            cleaned.append({"role": role, "content": content.strip()})
        model = data.get("model")
        if model is not None and not isinstance(model, str):
            raise ValidationError("Field 'model' must be a string when provided.")
        return cls(
            prediction=prediction,
            messages=cleaned,
            model=model.strip() if model else None,
            provider=_optional_provider(data),
        )


@dataclass(frozen=True)
class ReportRequest:
    prediction: dict[str, Any]
    explanation: str = ""

    @classmethod
    def from_dict(cls, data: Any) -> ReportRequest:
        if not isinstance(data, dict):
            raise ValidationError("Request body must be a JSON object.")
        prediction = data.get("prediction")
        if not isinstance(prediction, dict) or not prediction.get("smiles"):
            raise ValidationError("Field 'prediction' must be a prediction object containing 'smiles'.")
        explanation = data.get("explanation", "")
        if not isinstance(explanation, str):
            raise ValidationError("Field 'explanation' must be a string.")
        return cls(prediction=prediction, explanation=explanation)
