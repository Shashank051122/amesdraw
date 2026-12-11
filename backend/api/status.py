"""Status endpoint: GET /api/status."""

from __future__ import annotations

from flask import Blueprint, current_app, jsonify

from backend.llm.router import LLMRouter

bp = Blueprint("status", __name__)


@bp.get("/api/status")
def get_status():
    """Return local Ollama, cloud LLM providers, and trained ML model status."""
    client = current_app.extensions["ollama_client"]
    predictor = current_app.extensions["predictor"]
    settings = current_app.extensions["settings"]

    if isinstance(client, LLMRouter):
        llm_info = client.status_snapshot()
    else:
        models = client.list_models()
        ollama_up = bool(models) or client.is_reachable()
        llm_info = {
            "ollama_up": ollama_up,
            "ollama_model": settings.ollama_model,
            "models_available": models,
            "ai_ready": ollama_up,
            "llm_provider": "ollama",
            "active_provider": "ollama" if ollama_up else None,
            "active_model": settings.ollama_model,
            "providers": {
                "ollama": {
                    "label": "Ollama (Local)",
                    "available": ollama_up,
                    "models": models,
                    "default_model": settings.ollama_model,
                }
            },
        }

    return jsonify(
        {
            **llm_info,
            "ml_available": predictor.available,
            "ml_mode": predictor.mode,
            "metrics_summary": predictor.metrics_summary,
        }
    )
